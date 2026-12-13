#pragma once
// The two ELF64 records needed to patch a GPU kernel binary (the driver's "zebin" is an ELF file
// on every OS, but <elf.h> exists only on Linux). Field names follow the ELF specification.

#include <cstdint>

namespace ml::igpu::elf64 {

inline constexpr unsigned char kMagic[4] = {0x7F, 'E', 'L', 'F'};

struct FileHeader {
    unsigned char e_ident[16];
    std::uint16_t e_type;
    std::uint16_t e_machine;
    std::uint32_t e_version;
    std::uint64_t e_entry;
    std::uint64_t e_phoff;
    std::uint64_t e_shoff;  // file offset of the section header table
    std::uint32_t e_flags;
    std::uint16_t e_ehsize;
    std::uint16_t e_phentsize;
    std::uint16_t e_phnum;
    std::uint16_t e_shentsize;
    std::uint16_t e_shnum;     // number of section headers
    std::uint16_t e_shstrndx;  // index of the section that holds the section names
};
static_assert(sizeof(FileHeader) == 64);

struct SectionHeader {
    std::uint32_t sh_name;  // offset of the name in the section-name section
    std::uint32_t sh_type;
    std::uint64_t sh_flags;
    std::uint64_t sh_addr;
    std::uint64_t sh_offset;  // file offset of the contents
    std::uint64_t sh_size;
    std::uint32_t sh_link;
    std::uint32_t sh_info;
    std::uint64_t sh_addralign;
    std::uint64_t sh_entsize;
};
static_assert(sizeof(SectionHeader) == 64);

}  // namespace ml::igpu::elf64
