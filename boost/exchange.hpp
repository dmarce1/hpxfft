// SPDX-License-Identifier: BSL-1.0 OR GPL-2.0-or-later
#pragma once

// Private HPX implementation shared by the standalone and FFTW adapters.
// Include once in a translation unit after defining real, spawn_data and
// HPX_TRANSPOSE_NAME for the task dispatcher, integer root and HPX actions.
#include "slabs.hpp"

namespace {
void debug_fill(real* p, extent n)
{
#ifndef NDEBUG
    std::fill_n(p, n, std::numeric_limits<real>::signaling_NaN());
#else
    (void)p;
    (void)n;
#endif
}

// Eager channels can receive several packets before dispatch. Recycle storage
// at the allocator boundary, so the MPI parcelport can receive into it directly.
// Equal-sized packets share a free list across workers. The wire format needs
// no addresses, registration IDs or extra messages.
struct packet_allocator {
    using value_type = real;
    using buffer = std::unique_ptr<real[]>;
    struct bucket {
        std::size_t plans = 0;
        std::vector<buffer> idle;
    };
    static inline std::mutex lock;
    static inline std::map<std::size_t, bucket> buckets;

    template<class Archive>
    void serialize(Archive&, unsigned) {}

    real* allocate(std::size_t n) const
    {
        if (!n)
            return nullptr;
        {
            std::lock_guard guard(lock);
            auto it = buckets.find(n);
            if (it != buckets.end() && !it->second.idle.empty()) {
                auto& idle = it->second.idle;
                real* p = idle.back().release();
                idle.pop_back();
                return p;
            }
        }
        // Never wait here: another peer's packet can arrive before the
        // one that the execution loop is waiting for.
        auto* p = new real[n];
        debug_fill(p, n);
        return p;
    }

    void deallocate(real* p, std::size_t n) const noexcept
    {
        if (!p)
            return;
        buffer owner(p);
        std::lock_guard guard(lock);
        auto it = buckets.find(n);
        if (it != buckets.end()) {
            auto& idle = it->second.idle;
            if (idle.size() < idle.capacity())
                idle.emplace_back(std::move(owner));
        }
    }
};

using packet = hpx::serialization::serialize_buffer<real, packet_allocator>;

struct exchange_buffers {
    packet send;
    std::vector<std::size_t> registered;

    // Only retain sizes needed by live plans. Reserve pointers, not payloads.
    // Eager mode allows one inbound per peer plus the one being consumed.
    void expect(std::size_t n, std::size_t sites)
    {
        if (!n || std::find(registered.begin(), registered.end(), n) != registered.end())
            return;
        registered.push_back(n);
        std::lock_guard guard(packet_allocator::lock);
        auto& b = packet_allocator::buckets[n];
        ++b.plans;
        b.idle.reserve(sites);
    }

    ~exchange_buffers()
    {
        for (auto n : registered) {
            std::vector<packet_allocator::buffer> release;
            std::lock_guard guard(packet_allocator::lock);
            auto& bins = packet_allocator::buckets;
            auto it = bins.find(n);
            if (it != bins.end() && --it->second.plans == 0) {
                release.swap(it->second.idle);
                bins.erase(it);
            }
        }
    }
};

constexpr extent task_grain = (256 * 1024) / sizeof(real);

// Split contiguous row ranges with the host's HPX task launcher. Keep each task
// large enough to amortize scheduling. Only task indices are narrowed to int.
template<class F>
void parallel_rows(int workers, extent rows, extent elements, F run)
{
    // A 256 KiB block can use up to eight workers. Larger strips
    // need coarser tasks to amortize scheduling and sustain bandwidth.
    const extent grain = elements <= task_grain ? task_grain / 8 :
                         elements <= 8 * task_grain ? task_grain / 2 : task_grain;
    const auto jobs = static_cast<int>(std::min<extent>({workers, rows, elements / grain}));
    if (jobs <= 1) {
        run(0, rows);
        return;
    }
    const extent q = rows / jobs, r = rows % jobs;
    auto part = [&](extent first, extent last) {
        run(first * q + std::min(first, r), last * q + std::min(last, r));
    };
    HPX_TRANSPOSE_NAME(spawn_copy)(jobs, [](spawn_data* d) -> void* {
        (*static_cast<decltype(part)*>(d->data))(d->min, d->max);
        return nullptr;
    }, &part);
}

// A diagonal block stays on its owner. Swap each pair once. Pairing a short
// triangular row with a long one balances work without an index table.
void transpose_diagonal(int workers, real* a, extent n, extent pitch, extent tuple,
                        extent phase = 0, extent phases = 1)
{
    if (n < 2)
        return;
    // Row i has i swaps, and its mirror has n-1-i. Slice this combined
    // range so all row pairs can participate during every transfer.
    const extent lo = phase * (n - 1) / phases;
    const extent hi = (phase + 1) * (n - 1) / phases;
    auto swap_row = [&](extent i, extent begin, extent end) {
        for (extent j = begin; j < end; ++j) {
            real* left = a + (i * pitch + j) * tuple;
            real* right = a + (j * pitch + i) * tuple;
            std::swap_ranges(left, left + tuple, right);
        }
    };
    parallel_rows(workers, (n + 1) / 2, n * (hi - lo) * tuple,
        [&](extent first, extent last) {
            for (extent i = first; i < last; ++i) {
                swap_row(i, lo, std::min(i, hi));
                if (hi > i && i != n - 1 - i)
                    swap_row(n - 1 - i, std::max(i, lo) - i, hi - i);
            }
        });
}

// A narrow strip can have fewer output rows than workers, with up to
// several MiB per row. Split across tuples in that case. Each task still
// writes a disjoint rectangle and the wire layout is unchanged.
template<class F>
void parallel_block(int workers, extent rows, extent cols, extent tuple, F run)
{
    const extent width = cols * tuple;
    const bool across = rows < workers && cols > rows && width >= 2 * task_grain;
    parallel_rows(workers, across ? cols : rows, rows * width,
        [&](extent first, extent last) {
            if (across)
                run(0, rows, first, last);
            else
                run(first, last, 0, cols);
        });
}

void transpose_block(int workers, const real* src, real* dst, extent rows, extent cols,
                     extent src_pitch, extent dst_pitch, extent tuple)
{
    const auto bytes = tuple * sizeof(real);
    parallel_block(workers, cols, rows, tuple,
        [&](extent y0, extent y1, extent x0, extent x1) {
            for (extent y = y0; y < y1; ++y)
                for (extent x = x0; x < x1; ++x)
                    std::memcpy(dst + (y * dst_pitch + x) * tuple,
                                src + (x * src_pitch + y) * tuple, bytes);
        });
}

// Pack only the columns owned by the destination. A contiguous rectangle
// can refer to the input directly until the send completes.
real* pack(int workers, real* dst, real* src, matrix m, extent rows, slab cols)
{
    const extent width = cols.size * m.tuple;
    if (!rows || !width)
        return nullptr;
    src += cols.start * m.tuple;
    if (rows == 1 || cols.size == m.cols)
        return src;
    parallel_block(workers, rows, cols.size, m.tuple,
        [&](extent first, extent last, extent x0, extent x1) {
            const extent offset = x0 * m.tuple;
            const auto bytes = (x1 - x0) * m.tuple * sizeof(real);
            for (extent i = first; i < last; ++i)
                std::memcpy(dst + i * width + offset,
                            src + i * m.cols * m.tuple + offset, bytes);
        });
    return dst;
}

// Both peers split along the lower locality's axis. Its row strip is
// exactly the higher locality's column strip, including a short tail.
// Rectangular matrices have separate outgoing and incoming row ranges.
struct region {
    slab rows, cols;
};

// Use exact square tiles only if both peers can send the same number
// of full packets as the strip schedule. Compute the side once per plan.
extent tile_side(world w, matrix m, extent limit)
{
    if (!limit || m.rows != m.cols || m.rows % w.size)
        return 0;
    const extent n = m.rows / w.size;
    const extent count = limit / m.tuple;
    if (count < n || count >= n * n || count % n)
        return 0;
    const extent side = HPX_TRANSPOSE_NAME(isqrt)(count);
    return side > 1 && side * side == count && n % side == 0 ? side : 0;
}

template<class F>
void for_strips(world w, extent peer, matrix m, extent limit, extent tile, F visit)
{
    const auto x = w.partition(m.rows, w.here), y = w.partition(m.cols, w.here);
    const auto px = w.partition(m.rows, peer), py = w.partition(m.cols, peer);
    if ((!x.size || !py.size) && (!px.size || !y.size))
        return;
    region from{{x.size, 0}, py};
    if (limit && m.rows != m.cols) {
        // Use local rows on send and the partner's rows on receive.
        // Both ends must execute the same number of rendezvous even
        // if one direction has no data. One row is the minimum strip.
        auto step = [&](extent cols) {
            return cols ? std::max<extent>(1, limit / m.tuple / cols) : 0;
        };
        extent const a = step(py.size), b = step(y.size);
        extent const nx = a ? x.size : 0, np = b ? px.size : 0;
        for (extent i = 0, j = 0; i < nx || j < np;) {
            extent const ni = std::min(nx - i, a), nj = std::min(np - j, b);
            visit(region{{ni, i}, py}, region{{y.size, 0}, {nj, px.start + j}});
            i += ni;
            j += nj;
        }
        return;
    }
    if (!limit || x.size * py.size * m.tuple <= limit) {
        visit(from, region{{y.size, 0}, px});
        return;
    }
    const bool lower = w.here < peer;
    if (tile) {
        // The lower rank visits (i,j), its partner (j,i). The received
        // transpose replaces exactly the rectangle that was just sent.
        const extent k = x.size / tile;
        auto at = [&](extent i) {
            const extent row = lower ? i / k : i % k;
            const extent col = lower ? i % k : i / k;
            return region{{tile, row * tile}, {tile, py.start + col * tile}};
        };
        region current = at(0);
        for (extent i = 1; i < k * k; ++i) {
            const auto next = at(i);
            visit(current, current, next);
            current = next;
        }
        visit(current, current);
        return;
    }
    slab& slice = lower ? from.rows : from.cols;
    const extent step = std::max<extent>(1, limit / m.tuple / (lower ? py.size : x.size));
    const extent end = slice.start + slice.size;
    while (slice.start < end) {
        slice.size = std::min(step, end - slice.start);
        visit(from, from);
        slice.start += slice.size;
    }
}

// A zero budget selects one message per peer. Read once while planning
// and include it in the collective agreement before exchanging data.
extent buffer_limit(const char* name, extent kib)
{
    const char* value = std::getenv(name);
    if (value) {
        const auto* end = value + std::strlen(value);
        auto rc = std::from_chars(value, end, kib);
        if (rc.ec != std::errc{} || rc.ptr != end || kib < 0)
            throw std::invalid_argument(name);
    }
    return kib ? product(kib, 1024) / sizeof(real) : 0;
}

bool rendezvous_enabled()
{
    const char* value = std::getenv("HPXFFTW_RENDEZVOUS");
    if (!value || std::strcmp(value, "1") == 0)
        return true;
    if (std::strcmp(value, "0") == 0)
        return false;
    throw std::invalid_argument("invalid HPXFFTW_RENDEZVOUS");
}

// The collective planning sequence names one mailbox on each locality.
// With one slot, ready[peer] signals permission to send. A peer cannot
// advertise again until this site has consumed the token and sent data.
// With multiple slots, ready[slot] signals completion of incoming data.
struct mailbox {
    struct permission {
        hpx::id_type target;
        hpx::binary_semaphore ready{0};
    };
    const std::size_t id;
    std::vector<permission> peers;
    const std::size_t capacity;
    const unsigned slots;
    unsigned parity = 0;
    std::unique_ptr<real[]> receive;
    std::size_t received = 0;
    hpx::binary_semaphore complete{0};
    std::atomic<unsigned> pending{0};
    std::error_code error;

    // Wake the executing task only when both operations have finished.
    // The second arrival acquires the first one's data before signaling.
    void finish()
    {
        if (pending.fetch_sub(1, std::memory_order_acq_rel) == 1)
            complete.release();
    }

    mailbox(std::size_t key, world w, std::size_t n, unsigned buffers)
      : id(key), peers(w.size), capacity(n), slots(buffers),
        receive(n ? new real[n * buffers] : nullptr)
    {
        if (n)
            debug_fill(receive.get(), n * buffers);
        // Construct the unmanaged HPX ids once instead of allocating
        // their control blocks for each transpose.
        for (extent peer = 0; peer < w.size; ++peer)
            if (peer != w.here)
                peers[peer].target = hpx::naming::get_id_from_locality_id(
                    static_cast<std::uint32_t>(peer));
    }
};

struct transport {
    collective::channel_communicator channel;
    std::shared_ptr<mailbox> box;
    static inline std::mutex lock;
    static inline std::map<std::size_t, std::shared_ptr<mailbox>> active;

    void open(std::size_t id, world w, std::size_t capacity, unsigned slots)
    {
        box = std::make_shared<mailbox>(id, w, capacity, slots);
        std::lock_guard guard(lock);
        active.emplace(id, box);
    }

    ~transport()
    {
        if (box) {
            std::lock_guard guard(lock);
            active.erase(box->id);
        }
    }

    // Hold a reference while signaling. The last release can wake the
    // executing task and allow it to destroy the plan immediately.
    static std::shared_ptr<mailbox> find(std::size_t id)
    {
        std::lock_guard guard(lock);
        auto it = active.find(id);
        return it == active.end() ? nullptr : it->second;
    }
};

void notify_ready(std::size_t id, std::uint32_t rank)
{
    if (auto box = transport::find(id); box && rank < box->peers.size())
        box->peers[rank].ready.release();
}

// The sender borrows a packed prefix or a contiguous input slice until
// the parcel write callback. The receiving archive supplies the mailbox
// storage directly to HPX, including for MPI zero-copy array chunks.
// The local reference keeps the storage alive through action dispatch.
struct transfer {
    std::size_t id, count;
    real* data;
    std::shared_ptr<mailbox> destination;
    static constexpr unsigned shared = ~0u;
    unsigned slot = shared;

    template<class Archive>
    void save(Archive& ar, unsigned) const
    {
        // A slotted block contains at most 1/4 of the global array.
        // The two slot bits fit in the existing count field.
        const auto descriptor = slot == shared ? count : (count << 2) | slot;
        ar << id << descriptor;
        if (count)
            ar << hpx::serialization::make_array(data, count);
    }

    template<class Archive>
    void load(Archive& ar, unsigned)
    {
        ar >> id >> count;
        destination = transport::find(id);
        if (!destination)
            throw std::runtime_error("invalid HPX transpose destination");
        data = destination->receive.get();
        if (destination->slots > 1) {
            slot = static_cast<unsigned>(count & 3);
            count >>= 2;
            if (slot >= destination->slots || count != destination->capacity)
                throw std::runtime_error("invalid HPX peer block");
            data += slot * count;
        } else if (count > destination->capacity) {
            throw std::runtime_error("invalid HPX transpose length");
        }
        if (count)
            ar >> hpx::serialization::make_array(data, count);
    }

    HPX_SERIALIZATION_SPLIT_MEMBER()
};

void deliver_packet(transfer value)
{
    if (value.slot != transfer::shared) {
        value.destination->peers[value.slot].ready.release();
        return;
    }
    value.destination->received = value.count;
    value.destination->finish();
}
} // namespace

HPX_PLAIN_DIRECT_ACTION(notify_ready, HPX_TRANSPOSE_NAME(hpx_ready_action))
HPX_PLAIN_DIRECT_ACTION(deliver_packet, HPX_TRANSPOSE_NAME(hpx_packet_action))

namespace {
void exchange(world w, int workers, const transport& link,
              packet& send, matrix m, real* in, real* out, extent limit, extent tile)
{
    const slab x = w.partition(m.rows, w.here);
    const slab y = w.partition(m.cols, w.here);
    // XOR pairs all localities simultaneously for a power-of-two world.
    // The modular schedule also works with uneven or odd-sized worlds.
    const bool binary = (w.size & (w.size - 1)) == 0;
    // For a square, in-place XOR exchange the diagonal is independent
    // of every remote column. Hide its work behind the first transfer.
    bool deferred = link.box && binary && w.size > 1 && in == out &&
        m.rows == m.cols && m.rows >= w.size;
    // An equal, unsplit square block has the same row range on every
    // peer. Once the send completes, combine its unpack with packing
    // the next peer's disjoint columns into the existing send storage.
    const bool pipeline = deferred && x.size > 1 && m.rows % w.size == 0 &&
        (!limit || x.size * x.size * m.tuple <= limit);
    // Spread a large diagonal over the first peer's transfers. Limit
    // the number of HPX task batches for very small packet budgets.
    const extent parts = tile && deferred ? x.size / tile : 1;
    const extent phases = std::min<extent>(8, parts * parts);
    extent phase = 0;
    bool packed = false;
    for (extent round = 0; round < w.size; ++round) {
        const extent peer = binary ? (round ^ w.here) : (round + w.size - w.here) % w.size;
        if (peer == w.here) {
            if (deferred || !x.size || !y.size)
                continue;
            if (in == out)
                transpose_diagonal(workers, in + y.start * m.tuple, x.size, m.cols, m.tuple);
            else
                transpose_block(workers, in + y.start * m.tuple, out + x.start * m.tuple,
                                x.size, y.size, m.cols, m.rows, m.tuple);
            continue;
        }
        for_strips(w, peer, m, limit, tile, [&](region from, region to, region next = {}) {
            real* src = from.rows.start ? in + from.rows.start * m.cols * m.tuple : in;
            packet eager;
            const real* block;
            const auto expected = static_cast<std::size_t>(to.cols.size * to.rows.size * m.tuple);
            if (auto const& box = link.box) {
                // In the repeating four-rank XOR order 1,2,3, reuse
                // of a slot is ordered by the other two exchanges.
                // To send mask i again, A first receives mask k from
                // A^k. That rank first received mask j from A^k^j =
                // A^i, which had already unpacked A's previous block.
                // With two ranks a sender may lead by one transfer,
                // so alternate slots. No receive can overtake its reuse.
                const bool direct = box->slots > 1;
                const unsigned slot = !direct ? transfer::shared :
                    w.size == 2 ? box->parity : static_cast<unsigned>(round - 1);
                auto const& target = box->peers[peer].target;
                if (!direct) {
                    box->pending.store(2, std::memory_order_relaxed);
                    hpx::post<HPX_TRANSPOSE_NAME(hpx_ready_action)>(target, box->id,
                        static_cast<std::uint32_t>(w.here));
                }
                const auto count = static_cast<std::size_t>(from.rows.size * from.cols.size * m.tuple);
                real* data = packed ? send.data() :
                    pack(workers, send.data(), src, m, from.rows.size, from.cols);
                if (!direct)
                    box->peers[peer].ready.acquire();
                hpx::post_cb<HPX_TRANSPOSE_NAME(hpx_packet_action)>(target,
                    [box](std::error_code const& ec, auto const&) {
                        if (ec) {
                            // The peer may never answer. Leave this send's
                            // count outstanding so a late receive cannot
                            // release the waiter a second time.
                            box->error = ec;
                            box->complete.release();
                        } else if (box->slots > 1) {
                            box->complete.release();
                        } else {
                            box->finish();
                        }
                    }, transfer{box->id, count, data, {}, slot});
                if (deferred) {
                    try {
                        transpose_diagonal(workers, in + y.start * m.tuple,
                                           x.size, m.cols, m.tuple, phase, phases);
                        deferred = ++phase < phases;
                    } catch (...) {
                        // Keep borrowed input alive through the MPI write.
                        box->complete.acquire();
                        throw;
                    }
                }
                box->complete.acquire();
                if (box->error)
                    throw std::system_error(box->error);
                block = box->receive.get();
                if (direct) {
                    box->peers[slot].ready.acquire();
                    block += slot * expected;
                    if (w.size == 2)
                        box->parity ^= 1;
                } else if (box->received != expected) {
                    throw std::runtime_error("inconsistent HPX slab sizes");
                }
            } else {
                const collective::that_site_arg site(peer);
                auto receive = collective::get<packet>(link.channel, site);
                real* data = pack(workers, send.data(), src, m, from.rows.size, from.cols);
                const auto count = from.rows.size * from.cols.size * m.tuple;
                packet outgoing;
                if (count && data == send.data()) {
                    outgoing = send;
                    outgoing.resize_norealloc(count);
                } else if (count)
                    outgoing = packet(data, count, packet::reference);
                collective::set(link.channel, site, std::move(outgoing)).get();
                eager = receive.get();
                if (eager.size() != expected)
                    throw std::runtime_error("inconsistent HPX slab sizes");
                block = eager.data();
            }
            if (pipeline && round + 1 < w.size) {
                const auto dest = (round + 1) ^ w.here;
                next = {{x.size, 0}, {x.size, dest * x.size}};
            }
            packed = next.rows.size != 0;
            if (packed) {
                // The send buffer is free. The next tile is disjoint from
                // this one even when in and out refer to the same array.
                const extent n = next.rows.size;
                const extent width = n * m.tuple;
                const extent pitch = m.cols * m.tuple;
                auto* dst = out + to.rows.start * pitch + to.cols.start * m.tuple;
                const auto* source = in + next.rows.start * pitch + next.cols.start * m.tuple;
                auto* buffer = send.data();
                parallel_rows(workers, n, n * width, [&](extent first, extent last) {
                    for (extent i = first; i < last; ++i) {
                        std::memcpy(buffer + i * width, source + i * pitch, width * sizeof(real));
                        for (extent j = 0; j < n; ++j)
                            std::memcpy(dst + i * pitch + j * m.tuple,
                                        block + j * width + i * m.tuple, m.tuple * sizeof(real));
                    }
                });
            } else if (expected)
                transpose_block(workers, block,
                    out + (to.rows.start * m.rows + to.cols.start) * m.tuple,
                    to.cols.size, to.rows.size, to.rows.size, m.rows, m.tuple);
        });
    }
}
} // namespace
