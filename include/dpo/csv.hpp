#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace dpo::csv {

// Splits one CSV line into fields (RFC 4180 quoting: "a,b" and "" escapes).
// A trailing '\r' (Windows line ending) is ignored.
std::vector<std::string> split_row(std::string_view line);

}  // namespace dpo::csv
