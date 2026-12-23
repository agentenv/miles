// Pure C++17 implementation of sparse AdamW with AVX-512 and portable fallbacks.
// All code, comments, and identifiers are strictly in English.
//
// Threading: every multi-threaded call runs on one process-wide persistent worker pool. A training step updates
// hundreds of tables, so creating and joining threads per call costs more than many of the updates. Workers are
// created on first use, never exit, and can be pinned (Linux) to CPU sets with sparse_adamw_configure_pool.

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#define HAVE_LINUX_AFFINITY 1
#else
#define HAVE_LINUX_AFFINITY 0
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#define HAVE_ATFORK 1
#else
#define HAVE_ATFORK 0
#endif

#if defined(__x86_64__) && defined(__AVX512F__)
#include <immintrin.h>
#define HAVE_AVX512 1
#else
#define HAVE_AVX512 0
#endif

namespace {

inline uint16_t float_to_bfloat16_scalar(float val) {
    uint32_t x;
    std::memcpy(&x, &val, sizeof(x));
    uint32_t lsb = (x >> 16) & 1U;
    uint32_t rounding_bias = 0x7FFFU + lsb;
    x += rounding_bias;
    return static_cast<uint16_t>(x >> 16);
}

void update_slot_scalar(
    float* param_ptr,
    float* exp_avg_ptr,
    float* exp_avg_sq_ptr,
    const float* grad_ptr,
    uint16_t* bf16_out_ptr,
    int64_t slot_dim,
    float step_size,
    float sqrt_bc2,
    float beta1,
    float one_minus_beta1,
    float beta2,
    float one_minus_beta2,
    float eps
) {
    for (int64_t d = 0; d < slot_dim; ++d) {
        float g = grad_ptr[d];
        float m = beta1 * exp_avg_ptr[d] + one_minus_beta1 * g;
        float v = beta2 * exp_avg_sq_ptr[d] + one_minus_beta2 * (g * g);
        exp_avg_ptr[d] = m;
        exp_avg_sq_ptr[d] = v;

        float denom = (std::sqrt(v) / sqrt_bc2) + eps;
        float p = param_ptr[d] - step_size * (m / denom);
        param_ptr[d] = p;

        if (bf16_out_ptr != nullptr) {
            bf16_out_ptr[d] = float_to_bfloat16_scalar(p);
        }
    }
}

#if HAVE_AVX512
void update_slot_avx512(
    float* param_ptr,
    float* exp_avg_ptr,
    float* exp_avg_sq_ptr,
    const float* grad_ptr,
    uint16_t* bf16_out_ptr,
    int64_t slot_dim,
    float step_size,
    float sqrt_bc2,
    float beta1,
    float one_minus_beta1,
    float beta2,
    float one_minus_beta2,
    float eps
) {
    const __m512 v_beta1 = _mm512_set1_ps(beta1);
    const __m512 v_one_minus_beta1 = _mm512_set1_ps(one_minus_beta1);
    const __m512 v_beta2 = _mm512_set1_ps(beta2);
    const __m512 v_one_minus_beta2 = _mm512_set1_ps(one_minus_beta2);
    const __m512 v_step_size = _mm512_set1_ps(step_size);
    const __m512 v_sqrt_bc2 = _mm512_set1_ps(sqrt_bc2);
    const __m512 v_eps = _mm512_set1_ps(eps);

    int64_t d = 0;
    for (; d + 16 <= slot_dim; d += 16) {
        __m512 g = _mm512_loadu_ps(grad_ptr + d);
        __m512 m_old = _mm512_loadu_ps(exp_avg_ptr + d);
        __m512 m = _mm512_add_ps(_mm512_mul_ps(v_beta1, m_old), _mm512_mul_ps(v_one_minus_beta1, g));
        _mm512_storeu_ps(exp_avg_ptr + d, m);

        __m512 v_old = _mm512_loadu_ps(exp_avg_sq_ptr + d);
        __m512 g2 = _mm512_mul_ps(g, g);
        __m512 v = _mm512_add_ps(_mm512_mul_ps(v_beta2, v_old), _mm512_mul_ps(v_one_minus_beta2, g2));
        _mm512_storeu_ps(exp_avg_sq_ptr + d, v);

        __m512 denom = _mm512_add_ps(_mm512_div_ps(_mm512_sqrt_ps(v), v_sqrt_bc2), v_eps);
        __m512 update = _mm512_mul_ps(v_step_size, _mm512_div_ps(m, denom));

        __m512 p_old = _mm512_loadu_ps(param_ptr + d);
        __m512 p = _mm512_sub_ps(p_old, update);
        _mm512_storeu_ps(param_ptr + d, p);

        if (bf16_out_ptr != nullptr) {
            alignas(64) float p_arr[16];
            _mm512_store_ps(p_arr, p);
            for (int k = 0; k < 16; ++k) {
                bf16_out_ptr[d + k] = float_to_bfloat16_scalar(p_arr[k]);
            }
        }
    }

    if (d < slot_dim) {
        update_slot_scalar(
            param_ptr + d,
            exp_avg_ptr + d,
            exp_avg_sq_ptr + d,
            grad_ptr + d,
            bf16_out_ptr != nullptr ? bf16_out_ptr + d : nullptr,
            slot_dim - d,
            step_size,
            sqrt_bc2,
            beta1,
            one_minus_beta1,
            beta2,
            one_minus_beta2,
            eps
        );
    }
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// Persistent worker pool
// ---------------------------------------------------------------------------------------------------------------

// Counts the tasks of one call down to zero.
class Latch {
public:
    explicit Latch(int count) : remaining_(count) {}

    void count_down() {
        std::lock_guard<std::mutex> lock(mu_);
        if (--remaining_ == 0) {
            cv_.notify_all();
        }
    }

    void wait() {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return remaining_ == 0; });
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    int remaining_;
};

// One persistent thread with its own task queue, so a task can be sent to a chosen (pinned) worker.
class Worker {
public:
    Worker() {
        std::thread([this] { loop(); }).detach();
    }

    void submit(std::function<void()> task) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            queue_.push_back(std::move(task));
        }
        cv_.notify_one();
    }

    // Written by the worker's own thread inside a task, read after that task's latch released.
    std::vector<int> pinned_cpus;

private:
    void loop() {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [this] { return !queue_.empty(); });
                task = std::move(queue_.front());
                queue_.pop_front();
            }
            task();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> queue_;
};

class Pool {
public:
    // Grow to at least `count` workers and return them; existing workers keep their threads and affinity.
    std::vector<Worker*> workers(int count) {
        std::lock_guard<std::mutex> lock(mu_);
        while (static_cast<int>(workers_.size()) < count) {
            workers_.push_back(std::make_unique<Worker>());
            threads_created_.fetch_add(1);
        }
        std::vector<Worker*> out;
        out.reserve(workers_.size());
        for (auto& worker : workers_) {
            out.push_back(worker.get());
        }
        return out;
    }

    int size() {
        std::lock_guard<std::mutex> lock(mu_);
        return static_cast<int>(workers_.size());
    }

    int64_t threads_created() const {
        return threads_created_.load();
    }

private:
    std::mutex mu_;
    std::vector<std::unique_ptr<Worker>> workers_;
    std::atomic<int64_t> threads_created_{0};
};

std::mutex g_pool_mu;
// Never deleted: its threads block on their queues until the process exits.
Pool* g_pool = nullptr;

#if HAVE_ATFORK
// A forked child has none of the parent's threads: it starts with no pool and builds its own on first use.
void atfork_prepare() { g_pool_mu.lock(); }
void atfork_parent() { g_pool_mu.unlock(); }
void atfork_child() {
    g_pool = nullptr;
    g_pool_mu.unlock();
}
#endif

Pool& pool() {
    std::lock_guard<std::mutex> lock(g_pool_mu);
    if (g_pool == nullptr) {
#if HAVE_ATFORK
        static bool atfork_registered = false;
        if (!atfork_registered) {
            pthread_atfork(atfork_prepare, atfork_parent, atfork_child);
            atfork_registered = true;
        }
#endif
        g_pool = new Pool();
    }
    return *g_pool;
}

struct RowTask {
    int64_t begin;
    int64_t end;
    int worker;
};

// Run body(begin, end) for every task on its worker and wait for all of them. A single task runs on the caller.
template <typename Body>
void run_tasks(const std::vector<RowTask>& tasks, const Body& body) {
    if (tasks.empty()) {
        return;
    }
    if (tasks.size() == 1) {
        body(tasks[0].begin, tasks[0].end);
        return;
    }
    int max_worker = 0;
    for (const RowTask& task : tasks) {
        max_worker = std::max(max_worker, task.worker);
    }
    std::vector<Worker*> workers = pool().workers(max_worker + 1);
    Latch latch(static_cast<int>(tasks.size()));
    for (const RowTask& task : tasks) {
        workers[task.worker]->submit([&body, &latch, task] {
            body(task.begin, task.end);
            latch.count_down();
        });
    }
    latch.wait();
}

// `num_rows` rows in up to `num_threads` equal chunks, chunk t on worker t.
std::vector<RowTask> even_tasks(int64_t num_rows, int num_threads) {
    if (num_threads <= 0) {
        num_threads = static_cast<int>(std::max(1U, std::thread::hardware_concurrency()));
    }
    num_threads = static_cast<int>(std::min<int64_t>(num_threads, num_rows));
    std::vector<RowTask> tasks;
    tasks.reserve(num_threads);
    int64_t chunk = (num_rows + num_threads - 1) / num_threads;
    for (int t = 0; t < num_threads; ++t) {
        int64_t begin = t * chunk;
        int64_t end = std::min(begin + chunk, num_rows);
        if (begin < end) {
            tasks.push_back(RowTask{begin, end, t});
        }
    }
    return tasks;
}

#if HAVE_LINUX_AFFINITY
// Largest CPU id the affinity code handles; a larger id is ignored, never written into a mask.
constexpr int kMaxCpus = 8192;

// The CPUs of `cpus` that are inside `allowed`; ids outside [0, kMaxCpus) are dropped.
std::vector<int> allowed_subset(const std::vector<int>& cpus, const cpu_set_t* allowed, size_t set_bytes) {
    std::vector<int> out;
    for (int cpu : cpus) {
        if (cpu >= 0 && cpu < kMaxCpus && CPU_ISSET_S(cpu, set_bytes, allowed)) {
            out.push_back(cpu);
        }
    }
    return out;
}

// Pin the calling thread to `cpus` (already filtered); true when the kernel accepted the mask.
bool pin_current_thread(const std::vector<int>& cpus) {
    if (cpus.empty()) {
        return false;
    }
    cpu_set_t* set = CPU_ALLOC(kMaxCpus);
    if (set == nullptr) {
        return false;
    }
    size_t set_bytes = CPU_ALLOC_SIZE(kMaxCpus);
    CPU_ZERO_S(set_bytes, set);
    for (int cpu : cpus) {
        CPU_SET_S(cpu, set_bytes, set);
    }
    bool pinned = pthread_setaffinity_np(pthread_self(), set_bytes, set) == 0;
    CPU_FREE(set);
    return pinned;
}
#endif

struct UpdateArgs {
    float* param;
    float* exp_avg;
    float* exp_avg_sq;
    uint32_t* step_s;
    const float* grad;
    const int64_t* active_slot_ids;
    int64_t slot_dim;
    float lr;
    float beta1;
    float beta2;
    float eps;
    uint16_t* bf16_out;
};

void update_rows(const UpdateArgs& a, int64_t start_idx, int64_t end_idx) {
    const float one_minus_beta1 = 1.0f - a.beta1;
    const float one_minus_beta2 = 1.0f - a.beta2;
    for (int64_t i = start_idx; i < end_idx; ++i) {
        int64_t slot_idx = a.active_slot_ids[i];
        uint32_t s = a.step_s[slot_idx] + 1U;
        a.step_s[slot_idx] = s;

        float bc1 = 1.0f - std::pow(a.beta1, static_cast<float>(s));
        float bc2 = 1.0f - std::pow(a.beta2, static_cast<float>(s));
        float step_size = a.lr / bc1;
        float sqrt_bc2 = std::sqrt(bc2);

        float* p_ptr = a.param + slot_idx * a.slot_dim;
        float* m_ptr = a.exp_avg + slot_idx * a.slot_dim;
        float* v_ptr = a.exp_avg_sq + slot_idx * a.slot_dim;
        const float* g_ptr = a.grad + i * a.slot_dim;
        uint16_t* b_ptr = (a.bf16_out != nullptr) ? (a.bf16_out + i * a.slot_dim) : nullptr;

#if HAVE_AVX512
        update_slot_avx512(
            p_ptr, m_ptr, v_ptr, g_ptr, b_ptr,
            a.slot_dim, step_size, sqrt_bc2,
            a.beta1, one_minus_beta1, a.beta2, one_minus_beta2, a.eps
        );
#else
        update_slot_scalar(
            p_ptr, m_ptr, v_ptr, g_ptr, b_ptr,
            a.slot_dim, step_size, sqrt_bc2,
            a.beta1, one_minus_beta1, a.beta2, one_minus_beta2, a.eps
        );
#endif
    }
}

} // anonymous namespace

extern "C" {

int is_avx512_compiled() {
    return HAVE_AVX512;
}

// Number of persistent workers alive in this process.
int sparse_adamw_pool_size() {
    return pool().size();
}

// Threads this process's pool has ever created; constant across calls once the pool reached its size.
int64_t sparse_adamw_pool_threads_created() {
    return pool().threads_created();
}

// Make the pool hold at least `num_workers` workers and pin worker i to the CPUs
// cpu_ids[cpu_offsets[i] .. cpu_offsets[i + 1]). Only CPUs inside the calling thread's current affinity mask are
// used; a worker left with none of its CPUs stays unpinned. Returns the number of workers pinned (always 0 off
// Linux), or -1 on invalid arguments.
int sparse_adamw_configure_pool(const int32_t* cpu_ids, const int32_t* cpu_offsets, int num_workers) {
    if (num_workers <= 0 || cpu_ids == nullptr || cpu_offsets == nullptr) {
        return -1;
    }
    for (int i = 0; i < num_workers; ++i) {
        if (cpu_offsets[i] < 0 || cpu_offsets[i + 1] < cpu_offsets[i]) {
            return -1;
        }
    }
    std::vector<Worker*> workers = pool().workers(num_workers);
#if HAVE_LINUX_AFFINITY
    cpu_set_t* allowed = CPU_ALLOC(kMaxCpus);
    if (allowed == nullptr) {
        return 0;
    }
    size_t set_bytes = CPU_ALLOC_SIZE(kMaxCpus);
    CPU_ZERO_S(set_bytes, allowed);
    if (sched_getaffinity(0, set_bytes, allowed) != 0) {
        CPU_FREE(allowed);
        return 0;
    }
    std::vector<std::vector<int>> wanted(num_workers);
    for (int i = 0; i < num_workers; ++i) {
        std::vector<int> cpus(cpu_ids + cpu_offsets[i], cpu_ids + cpu_offsets[i + 1]);
        wanted[i] = allowed_subset(cpus, allowed, set_bytes);
    }
    CPU_FREE(allowed);

    std::atomic<int> pinned{0};
    Latch latch(num_workers);
    for (int i = 0; i < num_workers; ++i) {
        Worker* worker = workers[i];
        const std::vector<int>& cpus = wanted[i];
        worker->submit([worker, &cpus, &pinned, &latch] {
            if (pin_current_thread(cpus)) {
                worker->pinned_cpus = cpus;
                pinned.fetch_add(1);
            }
            latch.count_down();
        });
    }
    latch.wait();
    return pinned.load();
#else
    (void)workers;
    return 0;
#endif
}

// Copy the CPUs worker `worker` was pinned to into `out` (at most `capacity`) and return how many there are;
// 0 for an unpinned worker, -1 for a worker that does not exist.
int sparse_adamw_pool_worker_cpus(int worker, int32_t* out, int capacity) {
    if (worker < 0 || worker >= pool().size()) {
        return -1;
    }
    Worker* w = pool().workers(worker + 1)[worker];
    int count = static_cast<int>(w->pinned_cpus.size());
    for (int i = 0; i < count && i < capacity && out != nullptr; ++i) {
        out[i] = w->pinned_cpus[i];
    }
    return count;
}

// Update active rows [task_rows[2k], task_rows[2k + 1]) on pool worker task_workers[k], for k < num_tasks.
// The tasks must cover disjoint rows, and no slot id may appear in two tasks. Returns -1 on an invalid task.
int sparse_adamw_update_tasks(
    float* param,
    float* exp_avg,
    float* exp_avg_sq,
    uint32_t* step_s,
    const float* grad,
    const int64_t* active_slot_ids,
    int64_t num_active_slots,
    int64_t slot_dim,
    float lr,
    float beta1,
    float beta2,
    float eps,
    uint16_t* bf16_out,
    const int64_t* task_rows,
    const int32_t* task_workers,
    int num_tasks
) {
    if (num_active_slots <= 0 || slot_dim <= 0 || num_tasks <= 0) {
        return 0;
    }
    if (task_rows == nullptr || task_workers == nullptr) {
        return -1;
    }
    std::vector<RowTask> tasks;
    tasks.reserve(num_tasks);
    for (int k = 0; k < num_tasks; ++k) {
        int64_t begin = task_rows[2 * k];
        int64_t end = task_rows[2 * k + 1];
        if (begin < 0 || end > num_active_slots || begin > end || task_workers[k] < 0) {
            return -1;
        }
        if (begin < end) {
            tasks.push_back(RowTask{begin, end, static_cast<int>(task_workers[k])});
        }
    }
    const UpdateArgs args{
        param, exp_avg, exp_avg_sq, step_s, grad, active_slot_ids, slot_dim, lr, beta1, beta2, eps, bf16_out
    };
    run_tasks(tasks, [&args](int64_t begin, int64_t end) { update_rows(args, begin, end); });
    return 0;
}

int sparse_adamw_update(
    float* param,
    float* exp_avg,
    float* exp_avg_sq,
    uint32_t* step_s,
    const float* grad,
    const int64_t* active_slot_ids,
    int64_t num_active_slots,
    int64_t slot_dim,
    float lr,
    float beta1,
    float beta2,
    float eps,
    uint16_t* bf16_out,
    int num_threads
) {
    if (num_active_slots <= 0 || slot_dim <= 0) {
        return 0;
    }
    const UpdateArgs args{
        param, exp_avg, exp_avg_sq, step_s, grad, active_slot_ids, slot_dim, lr, beta1, beta2, eps, bf16_out
    };
    run_tasks(
        even_tasks(num_active_slots, num_threads),
        [&args](int64_t begin, int64_t end) { update_rows(args, begin, end); }
    );
    return 0;
}

int zero_moments_c(
    float* exp_avg,
    float* exp_avg_sq,
    uint32_t* step_s,
    int64_t num_slots,
    int64_t slot_dim,
    int reset_steps,
    int num_threads
) {
    if (num_slots <= 0 || slot_dim <= 0) {
        return 0;
    }

    auto zero_rows = [&](int64_t start_slot, int64_t end_slot) {
        int64_t num_elements = (end_slot - start_slot) * slot_dim;
        std::memset(exp_avg + start_slot * slot_dim, 0, num_elements * sizeof(float));
        std::memset(exp_avg_sq + start_slot * slot_dim, 0, num_elements * sizeof(float));
        if (reset_steps && step_s != nullptr) {
            std::memset(step_s + start_slot, 0, (end_slot - start_slot) * sizeof(uint32_t));
        }
    };
    run_tasks(even_tasks(num_slots, num_threads), zero_rows);
    return 0;
}

} // extern "C"
