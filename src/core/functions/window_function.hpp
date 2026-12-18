#pragma once

#include <cstdint>

namespace yaap {

enum class WindowFunctionKind : uint8_t {
	UNKNOWN = 0,
	ROW_NUMBER,
	RANK,
	DENSE_RANK,
	SUM,
	COUNT_STAR,
	COUNT,
	AVG,
	MIN,
	MAX,
	LAG,
	LEAD,
	FIRST_VALUE,
	LAST_VALUE,
	NTH_VALUE,
	NTILE,
	PERCENT_RANK,
	CUME_DIST,
};

}  // namespace yaap
