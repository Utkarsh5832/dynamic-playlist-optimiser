#include <gtest/gtest.h>

#include "dpo/csv.hpp"

using dpo::csv::split_row;
using Fields = std::vector<std::string>;

TEST(SplitRow, PlainFields) {
    EXPECT_EQ(split_row("a,b,c"), (Fields{"a", "b", "c"}));
}

TEST(SplitRow, EmptyFields) {
    EXPECT_EQ(split_row(",x,"), (Fields{"", "x", ""}));
}

TEST(SplitRow, QuotedCommaStaysInField) {
    EXPECT_EQ(split_row(R"(1,"Hello, World",2)"), (Fields{"1", "Hello, World", "2"}));
}

TEST(SplitRow, EscapedQuote) {
    EXPECT_EQ(split_row(R"("say ""hi""",x)"), (Fields{R"(say "hi")", "x"}));
}

TEST(SplitRow, IgnoresTrailingCarriageReturn) {
    EXPECT_EQ(split_row("a,b\r"), (Fields{"a", "b"}));
}
