// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include "w8a8_bindings.hpp"

PYBIND11_MODULE(_native_C, module)
{
    deepep::megamoe_native::RegisterW8A8Plans(module);
}
