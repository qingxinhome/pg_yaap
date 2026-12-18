#pragma once

#include "optimizer/access_path_provider.hpp"

namespace yaap::postgres {

class PgAccessPathProvider final : public yaap::AccessPathProvider {
public:
	static const PgAccessPathProvider &Instance() noexcept;

	bool SelectTableAccessPath(
		const yaap::TableAccessPathRequest &request,
		yaap::TableAccessPath &out_path) const override;
};

}  // namespace yaap::postgres
