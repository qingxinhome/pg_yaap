#include "operators/sort_window/window_peer_index.hpp"
#include "operators/sort_window/window_partition.hpp"

namespace pg_yaap::pipeline::window_detail {

void
BuildRunPeerInfo(const TupleDataLayout *layout,
                 const SortKeyDesc *order_keys,
                 uint16_t n_order_keys,
                 const PgVector<WindowRowPtr> &rows,
                 size_t run_start,
                 size_t run_end,
                 WindowRunPeerInfo &out)
{
	out.groups.clear();
	out.row_to_group.clear();
	const size_t run_len = run_end - run_start;
	if (run_len == 0)
		return;
	out.row_to_group.resize(run_len, 0);
	if (n_order_keys == 0)
	{
		out.groups.push_back(WindowPeerGroup{run_start, run_end});
		return;
	}
	size_t pg = run_start;
	while (pg < run_end)
	{
		size_t pg_end = pg + 1;
		while (pg_end < run_end &&
		       SameOrderKeys(layout, order_keys, n_order_keys, rows[pg], rows[pg_end]))
			++pg_end;
		const uint32_t gid = static_cast<uint32_t>(out.groups.size());
		out.groups.push_back(WindowPeerGroup{pg, pg_end});
		for (size_t k = pg; k < pg_end; ++k)
			out.row_to_group[k - run_start] = gid;
		pg = pg_end;
	}
}

}  // namespace pg_yaap::pipeline::window_detail
