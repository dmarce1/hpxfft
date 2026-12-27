// SPDX-License-Identifier: BSL-1.0 OR GPL-2.0-or-later
#include "fftw3-hpx-runtime.hpp"

#include <hpx/datastructures/detail/flat_set.hpp>
#include <hpx/datastructures/detail/small_vector.hpp>
#include <hpx/modules/concurrency.hpp>
#include <hpx/modules/resource_partitioner.hpp>
#include <hpx/modules/schedulers.hpp>
#include <hpx/modules/thread_pools.hpp>

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <string_view>
#include <utility>
#include <vector>

namespace fftw_hpx::detail {
namespace {

// The single explicit producer needs no implicit producer lookup table.
// Start with four blocks in its index. The index and queue grow as needed.
struct staging_traits : hpx::concurrency::ConcurrentQueueDefaultTraits {
    static constexpr std::size_t INITIAL_IMPLICIT_PRODUCER_HASH_SIZE = 0;
    static constexpr std::size_t EXPLICIT_INITIAL_INDEX_SIZE = 4;
    static constexpr std::size_t QUEUE_BLOCK_SIZE = 4;
};

// HPX can stage work on any worker from any other worker. Use one
// explicit producer per destination so a different submitting worker
// can reuse the same blocks. Only enqueues share the producer lock.
template<class T>
class fifo {
    std::mutex mutex;
    hpx::concurrency::ConcurrentQueue<T, staging_traits> tasks{0};
    hpx::concurrency::ProducerToken producer{tasks};

public:
    explicit fifo(std::size_t)
    {
        if (!producer.valid())
            throw std::bad_alloc();
    }

    bool push(T&& task)
    {
        std::lock_guard guard(mutex);
        if (!tasks.enqueue(producer, std::move(task)))
            throw std::bad_alloc();
        return true;
    }

    bool pop(T& task, bool /* steal */)
    {
        return tasks.try_dequeue_from_producer(producer, task);
    }
};

struct staged_tasks {
    // One live ID per scheduled task. Most FFT worker queues contain only
    // the current leaf and a few outstanding continuations. Keep four IDs
    // inline and grow for nested work. The HPX queue holds its mutex while
    // it updates or enumerates the index. No iterator survives an update.
    // HPX 2.0 without the optional thread-index patch ignores this alias.
    using id = hpx::threads::thread_id_type;
    using thread_map_type = hpx::detail::flat_set<id, std::less<id>,
        hpx::detail::small_vector<id, 4>>;


    template<class T>
    struct apply { using type = fifo<T>; };
};

// HPX starts every worker and priority queue with 128 nodes. The FFT
// normally has only a few ready or retired tasks per worker. Keep the
// original lock-free backends and let their free lists grow on demand.
template<class Policy>
struct short_reserve {
    template<class T>
    struct apply {
        using backend = typename Policy::template apply<T>::type;
        struct type : backend {
            explicit type(std::size_t) : backend(4) {}
        };
    };
};

// Each high-priority queue can retain its own stackful control task.
// Concentrate these on the first 32 workers. Normal queues, work
// stealing and the worker count used for FFTs are unchanged.
std::unique_ptr<hpx::threads::thread_pool_base> make_pool(
    hpx::threads::thread_pool_init_parameters p,
    hpx::threads::policies::thread_queue_init_parameters q)
{
    namespace policy = hpx::threads::policies;
    using scheduler = policy::local_priority_queue_scheduler<std::mutex,
        short_reserve<policy::lockfree_fifo>, staged_tasks,
        short_reserve<policy::default_local_priority_queue_scheduler_terminated_queue>>;
    scheduler::init_parameter_type init(p.num_threads_, p.affinity_data_,
        (std::min)(p.num_threads_, std::size_t{32}), q, "fftw-local-priority-fifo");
    auto sched = std::make_unique<scheduler>(init);
    const auto mask = hpx::resource::get_partitioner().get_pool_pus_mask(p.name_);
    sched->set_scheduler_mode(p.mode_, mask);
    sched->update_scheduler_mode(policy::scheduler_mode::enable_stealing_numa, true, mask);
    return std::make_unique<hpx::threads::detail::scheduled_thread_pool<scheduler>>(
        std::move(sched), p);
}

bool explicit_scheduler(const std::vector<std::string>& config)
{
    for (std::string_view key : config)
        if (key.find("hpx.scheduler") != key.npos ||
            key.find("hpx.numa_sensitive") != key.npos ||
            key.find("hpx.thread_queue.high_priority_queues") != key.npos)
            return true;
    return false;
}

void configure_pool(hpx::resource::partitioner& rp,
                    const hpx::program_options::variables_map& vm)
{
    if (vm.count("hpx:queuing") || vm.count("hpx:high-priority-threads") ||
        vm.count("hpx:numa-sensitive") ||
        (vm.count("hpx:config") && !vm["hpx:config"].defaulted()) ||
        (vm.count("hpx:ini") &&
            explicit_scheduler(vm["hpx:ini"].as<std::vector<std::string>>())))
        return;
    rp.create_thread_pool(rp.get_default_pool_name(), &make_pool);
}

} // namespace

void configure_queues(hpx::init_params& params)
{
    if (!params.rp_callback && !std::getenv("HPXFFTW_KEEP_HPX_QUEUES") &&
        !explicit_scheduler(params.cfg))
        params.rp_callback = &configure_pool;
}

} // namespace fftw_hpx::detail
