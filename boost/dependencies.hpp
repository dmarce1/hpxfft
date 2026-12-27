// SPDX-License-Identifier: BSL-1.0 OR GPL-2.0-or-later
#pragma once

#include <hpx/include/plain_actions.hpp>
#include <hpx/async_distributed/post.hpp>
#include <hpx/async_distributed/detail/post_callback.hpp>
#include <hpx/synchronization/binary_semaphore.hpp>
#include <hpx/collectives/all_reduce.hpp>
#include <hpx/collectives/channel_communicator.hpp>
#include <hpx/runtime_local/get_locality_id.hpp>
#include <hpx/runtime_local/get_num_all_localities.hpp>
#include <hpx/serialization/serialize_buffer.hpp>
#include <hpx/serialization/array.hpp>
#include <hpx/threading/thread.hpp>
#include <hpx/threading_base/threading_base_fwd.hpp>
#include <hpx/threading_base/scheduler_base.hpp>
#include <hpx/config/version.hpp>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdlib>
#include <cstddef>
#include <cstring>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>
