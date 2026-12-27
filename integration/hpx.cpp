/* SPDX-License-Identifier: GPL-2.0-or-later
 * FFTW loop scheduling on the application's HPX runtime.
 */

#include <hpx/executors/parallel_executor.hpp>
#include <atomic>
#include <cstdint>
#include <hpx/threading_base/thread_helpers.hpp>
#include <hpx/threading_base/thread_num_tss.hpp>
#include <hpx/threading_base/thread_pool_base.hpp>
#include <hpx/synchronization/binary_semaphore.hpp>
#include <hpx/synchronization/latch.hpp>
#include <hpx/threading_base/threading_base_fwd.hpp>

extern "C" {
#include "api/api.h"
#include "threads/threads.h"
}

int X(ithreads_init)(void)
{
     /* HPX owns the worker pool. FFTW runs inside an HPX task on each
        locality and never starts, stops, or resizes the runtime. */
     return hpx::threads::get_self_ptr() == nullptr;
}

void X(threads_cleanup)(void)
{
}

void X(threads_register_planner_hooks)(void)
{
     /* Measurement may suspend the planner while it waits for child
        tasks. Contending planners must yield the worker to those tasks. */
     static hpx::binary_semaphore available(1);
     static const bool installed = [] {
          X(set_planner_hooks)([] { available.acquire(); },
                               [] { available.release(); });
          return true;
     }();
     UNUSED(installed);
}

static void launch(int loopmax, int nthr, spawn_function proc, void *data,
                   bool leaf)
{
     A(loopmax >= 0);
     A(nthr > 0);
     A(proc);

     if (!loopmax) return;

     /* Same contiguous blocks and logical worker indices as the FFTW
        solvers. Use ceiling division that cannot overflow at INT_MAX. */
     const int block = 1 + (loopmax - 1) / nthr;
     const int jobs = 1 + (loopmax - 1) / block;
     const auto job = [=](int i) {
          return spawn_data{i * block, i == jobs - 1 ? loopmax : (i + 1) * block,
                            i, data};
     };

     if (X(spawnloop_callback)) {
          spawn_data *args;
          const size_t bytes = sizeof(spawn_data) * jobs;
          BUF_ALLOC(spawn_data *, args, bytes);
          for (int i = 0; i < jobs; ++i)
               args[i] = job(i);
          X(spawnloop_callback)(proc, args, sizeof(spawn_data), jobs,
                                X(spawnloop_callback_data));
          BUF_FREE(args, bytes);
          return;
     }

     const auto run = [&](int i) {
          spawn_data d = job(i);
          proc(&d);
     };
     if (jobs == 1) {
          run(0);
          return;
     }

     /* Leaf transforms and transposes never suspend. Use the OS worker
        stack for them. A nested FFT can wait for its children and still
        needs a stackful HPX thread. Signal the latch only once. */
     const auto stack = leaf ? hpx::threads::thread_stacksize::nostack :
                               hpx::threads::thread_stacksize::default_;
     hpx::latch done(1);
     std::atomic<int> pending{jobs - 1};
     const auto finish = [&](int n) {
          if (pending.fetch_sub(n, std::memory_order_acq_rel) == n)
               done.count_down(1);
     };
     const auto child = [&](int index) {
          run(index);
          finish(1);
     };

     /* Repeated leaf loops touch the same slices. Prefer the same worker
        for each one, allowing HPX to steal work. Run our own slice inline
        so that no worker gets two jobs while another is left idle. */
     auto *pool = hpx::threads::get_self_ptr() ?
          hpx::this_thread::get_pool() : nullptr;
     const auto width = leaf && pool ? pool->get_os_thread_count() : 0;
     const bool place = jobs - 1 <= INT16_MAX &&
          static_cast<std::size_t>(jobs) <= width;
     const auto self = place ? hpx::get_local_worker_thread_num() :
                               static_cast<std::size_t>(jobs - 1);
     // When there are fewer jobs than workers, spread substantial
     // leaf batches over the pool. The caller takes its own interval.
     const bool spread = leaf && jobs >= 16 && width <= INT16_MAX &&
          width > static_cast<std::size_t>(jobs) && self < width;
     const int local = spread ? static_cast<int>(self * jobs / width) :
          self < static_cast<std::size_t>(jobs) ? static_cast<int>(self) : jobs - 1;
     /* Swap local with the final slot. Use the same permutation if a
        submission fails and the caller must finish the remaining work. */
     const auto index = [=](int slot) {
          return slot == local ? jobs - 1 : slot;
     };

     int i = 0;
     try {
          for (; i < jobs - 1; ++i) {
               const int k = index(i);
               hpx::threads::thread_schedule_hint hint;
               if (place)
                    hint = hpx::threads::thread_schedule_hint(
                         static_cast<std::int16_t>(spread ?
                              (k * width + jobs - 1) / jobs : k));
               hpx::execution::parallel_executor exec(pool,
                    hpx::threads::thread_priority::default_, stack, hint);
               exec.post([&child, k] { child(k); });
          }
     } catch (...) {
          /* Finish unqueued blocks in the caller and join submitted work. */
          finish(jobs - 1 - i);
     }
     for (; i < jobs - 1; ++i)
          run(index(i));
     run(local);
     done.wait();
}

void X(spawn_loop)(int loopmax, int nthr, spawn_function proc, void *data)
{
     launch(loopmax, nthr, proc, data, false);
}

void X(spawn_leaf)(int loopmax, int nthr, spawn_function proc, void *data)
{
     launch(loopmax, nthr, proc, data, true);
}

void X(spawn_copy)(int jobs, spawn_function proc, void *data)
{
     launch(jobs, jobs, proc, data, true);
}
