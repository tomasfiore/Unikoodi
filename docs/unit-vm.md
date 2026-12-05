# Unit VM — system architecture (plan)

Status: **design proposal**, nothing implemented yet. This document fixes the architecture
of a virtual machine whose entire state — registers, program, memory, devices — is one Unit,
so that the rest of `unikoodi` (paths, typed cells, diff/patch, digests, `.unit` files, the
viewer) works on running machines unchanged. Decisions still open are collected at the end.

> **Note (cells, format 2).** This plan was written when a cell was one character and int
> cells held 0–5. Cells are now values — words, ints of any size, bools, colours, unorms,
> empty — so a machine word could be one int cell instead of 25 digit cells, and an opcode
> one word cell. The layout below still works as written (digit cells are ints 0–4); which
> of the two to build is open decision D7.

## 1. Principles

1. **The machine is a value.** A machine state is one immutable Unit. Executing an
   instruction is a pure function `step(machine) -> machine`. There is no hidden state:
   saving the Unit saves the machine, two equal Units are the same machine, and keeping an
   old Unit is a perfect snapshot.
2. **Addresses are paths.** Every address is a Unit path. A path of full length names a
   cell; a shorter path names a branch of `5**k` cells. The machine therefore addresses
   memory at every granularity — cell, word, page, region — with the same mechanism, and
   alignment is simply "being a branch".
3. **Everything is cells.** Numbers are base-5 digit cells, flags are bool cells, text is
   characters, pixels are picture characters (`rgb64`, …). No new encodings: the VM uses
   `unikoodi.cells` as it is.
4. **Branch operations are first-class.** Copying, comparing, clearing and allocating whole
   branches are single instructions that cost *O(depth)*, not *O(size)*, because the
   storage layer shares structure (§3).
5. **Deterministic.** The host feeds the outside world in only as logged patches applied
   between instructions, so every run can be replayed exactly.

## 2. The machine Unit

A machine of **depth M** (default 14: 5¹⁴ ≈ 6.1 × 10⁹ cells, almost all empty and free —
see §3) is split by its first path digit into five regions of `5**(M-1)` cells:

```
machine (depth M)
├── 0  CPU        registers, pc, flags, fault, cycle counter
├── 1  code       the program, one instruction per word
├── 2  heap       data
├── 3  stack      call frames (grows upward from its start)
└── 4  devices    console, clock, input, framebuffer, mounts, mailboxes
```

The regions are a convention of the boot layout, not of the hardware: all five are
addressable with the same instructions (von Neumann). A protection bit per region in the
CPU branch can make `code` read-only and `devices` host-owned (open decision D5).

### Words

A **word** is a depth-2 branch: 25 cells holding 25 base-5 digits (int cells 0–4), most
significant first — the same "count" representation as `Layout` in `examples/unitgame.py`.

- Range: 0 … 5²⁵ − 1 = 298 023 223 876 953 124 (≈ 2⁵⁸).
- Arithmetic is modulo 5²⁵; negative numbers are 5's complement (D2: or balanced quinary).
- A word is aligned by construction: it is a branch.
- The sixth integer value of an int cell, `5`, never appears in a number; instruction
  fields use it as **"absent"**.

### Addresses at every level

An address is a number interpreted **at a level L**: the index of a branch of `5**L` cells
among all `5**(M-L)` such branches. Its base-5 digits are that branch's path, so address
arithmetic is ordinary arithmetic (`+1` is the next sibling branch), and converting
between levels is a digit shift (multiply or divide by `5**k`):

| level L | branch size | an address names | example use |
|---|---|---|---|
| 0 | 1 cell | a character / typed value | string bytes, flags |
| 2 | 25 cells | a word | integers, instructions |
| 3 | 125 cells | a sentence-sized block | small records (a chess position is one) |
| 6 | 15 625 cells | a page | a 125 × 125 framebuffer, one viewer cube |
| M−1 | a region | a region | whole-program copy |

Every memory instruction carries its level, so "load a cell", "load a word" and "copy a
page" are the same instruction with a different level field.

### CPU branch (region 0)

Laid out in words, like the games' `UI` layouts:

| words | content |
|---|---|
| 0–24 | **register file** R0–R24 (one depth-4 branch: 25 words = 625 cells). R0 always reads 0; R24 = SP, R23 = FP, R22 = link |
| 25 | PC (a word address in level 2) |
| 26 | flags: bool cells `zero`, `neg`, `carry`, `overflow`, `halted`, `fault`, `interrupts` |
| 27 | fault code and faulting PC |
| 28 | cycle counter |
| 29 | fault vector, interrupt vector |
| 30–34 | region protection bits, device-ready bits |

Because registers are cells, the viewer, `Unit.diff` and the debugger read them like any
other memory.

## 3. Storage layer: a persistent Unit tree

Today's `Unit` wraps a flat `str`. That is ideal for text and files, but a machine writes
memory millions of times, and each write would copy the whole string. The VM therefore
needs a second representation of the same abstract Unit:

**`UnitTree`** (`unikoodi/vm/tree.py`) — a persistent 5-ary tree:

- A node is either a **leaf** (a 5-character string) or an **inner node** (a tuple of 5
  child nodes). Nodes are immutable.
- **Hash-consing:** nodes are interned by content, so equal branches are the same object.
  Branch equality is an identity check (*O(1)*), and a node's digest is computed once.
- **Canonical uniform nodes:** the all-empty branch of each level (and any uniform branch,
  memoised per value) exists once, so a 6-billion-cell machine that uses a few kilobytes
  costs a few kilobytes.
- **Writes copy one path:** setting a cell rebuilds the `M` nodes from the root to it;
  copying a branch is a pointer write — *O(M)* either way.
- **Cached aggregates per node:** count of non-empty cells, and the largest all-empty
  child level. These make "find a free branch of level L" an *O(M)* walk (§5, `BALLOC`) —
  a 5-ary buddy allocator in the memory itself.
- **Interop:** `UnitTree.from_unit(u)`, `.to_unit()` (for depths that fit in memory as
  text), `get/set(path)`, `branch(path)`, `with_branch(path, node)`, `diff(other)` (walks
  only nodes that differ), `digest()` equal to `Unit.digest()` of the flat text.

**Snapshots** use a sparse sibling of the `.unit` file, `UNITPACK/1`: the same 4096-byte
JSON header (`depth`, `pad`, root digest, `extra`), then a table of unique nodes (leaves as
5 characters, inner nodes as 5 node ids). Shared and empty branches are stored once, so
snapshots of a long run share almost everything; `.unit` remains the format for dense text.

## 4. Instructions

An instruction is one **word** (25 cells), so code and data share one format and the PC is
a level-2 address. The word's five depth-1 groups are five fields of 5 cells:

```
cells   0     1     2     3     4   |  5 … 9   | 10 … 14  | 15 … 19  | 20 … 24
field   op  cond  lvl₁  lvl₀  ext   | operand A | operand B | operand C | literal
```

- **op** is a *text character* (`+`, `-`, `L`, `S`, `J`, …), so a program is readable as
  text and a disassembler is nearly a table lookup.
- **cond** (int 0–5): always, zero, non-zero, negative, carry, `5` = never (a no-op that
  can carry data).
- **lvl₁ lvl₀**: the level of a memory/branch operation, 0 … 24 in two digits.
- **ext**: modifiers (signed/unsigned, set-flags, typed-check), `5` = none.
- **Operand** = `[mode, d, d, d, d]`, mode (int 0–5):

| mode | meaning | the four digits |
|---|---|---|
| 0 | register | register number (2 digits) |
| 1 | small immediate | value 0 … 624 |
| 2 | memory at register | register holding the address (at the instruction's level) |
| 3 | memory at register + offset | register (2 digits), offset (2 digits) |
| 4 | PC-relative | signed offset in words |
| 5 | absent / use the literal field or the next word | — |

Large constants live in the following word (mode 5), exactly like data.

### Instruction set (initial)

| group | instructions |
|---|---|
| data | `L` load, `S` store, `M` move (all take a level: cell, word, or branch), `K` load constant |
| arithmetic (mod 5²⁵) | `+ - * / %`, `C` compare, `N` negate (complement) |
| digits (base-5 analogues of bit ops) | `<` `>` shift by digits (× / ÷ `5**k`), `D` get/set one digit, `&` `|` digit-wise min / max, `~` digit-wise `4 − d` |
| cells & text | `T` read the kind of a cell (int / bool / unorm / empty / char), `U` code point of a character cell → number and back, `V` unorm ↔ number |
| **branches** | `BCOPY L src dst` (share, *O(M)*), `BFILL L dst value`, `BCLEAR L dst`, `BEQ L a b` (*O(1)* via interning), `BHASH L a → R`, `BCOUNT L a → R` (non-empty cells, cached), `BALLOC L region → R` (first all-empty branch), `BFREE` = `BCLEAR`, `BFIND L needle hay → R` (*O(n)*) |
| control | `J` jump (conditional via cond), `CALL`, `RET`, `SYS` host call, `H` halt, `I` return from interrupt |

A conditional field on every instruction makes most branches unnecessary in straight-line
code; a `SYS` call is just a store into a device branch followed by a yield (§6).

### Faults

Divide by zero, a typed check that fails, a write to a protected region, an address past
the machine, or an undefined op set the `fault` flag and code, store the PC, and jump to
the fault vector; with no vector the machine halts. A fault is state, so it can be
inspected and the machine resumed by patching it.

## 5. Memory management

- **Allocation is a tree query.** `BALLOC L, region` returns the first all-empty branch of
  level L inside a region, found in *O(M)* through the cached "largest empty child level";
  freeing is clearing the branch. Fragmentation behaves like a 5-ary buddy system: sizes
  are powers of five and blocks are always aligned.
- **Copy-on-write for free.** Copying a structure (a string, a record, a whole heap) is
  `BCOPY`; the copy shares nodes until either side is written.
- **Immutable data structures in hardware.** Because equal branches are one node,
  `BEQ` compares two strings or records of any size in one instruction, and a program can
  use branches as hash-consed values (memo tables, sets of positions).

## 6. Execution

```python
def step(m: UnitTree) -> UnitTree: ...           # one instruction, pure
def run(m, *, max_cycles, events=()) -> UnitTree: # applies events at instruction boundaries
```

- `step` decodes the word at PC, reads operands, writes results, advances PC and the cycle
  counter, and returns the new root. Nothing outside the Unit changes.
- **Events** from the host (a key, a clock tick, a file read finishing) are `(cycle,
  patch)` pairs applied between instructions. Logging them gives exact **replay**.
- **Interrupts**: after an event marks a device ready and interrupts are on, the CPU saves
  PC and flags to the stack and jumps to the interrupt vector.
- **Time travel**: the debugger keeps every k-th root (they share almost all nodes) and
  re-executes from the nearest one to step backwards; `diff` between two roots shows
  exactly what an instruction or a whole run changed.
- **Yield**: `SYS` and `H` end a `run` slice so the host can service devices.

## 7. Devices (region 4)

Each device is a branch with a documented layout; the host reads and writes it only
between instructions.

| device | branch | layout |
|---|---|---|
| console out | level 6 | ring of character cells + head/tail words; the host prints and advances tail |
| console in | level 6 | ring the host fills; a ready bit raises an interrupt |
| clock | 1 word | cycles and host time, written by the host (logged, so replay is exact) |
| random | 1 word | seeded by the host, logged |
| **framebuffer** | level 6 | a 125 × 125 picture in `rgb64` cells with the interleaved `(y, x)` path order of `Unit.from_image`, so `Unit.to_image` and the viewer show it directly |
| **mounts** | level k | the host maps a `.unit` file (a book, Wikipedia shard, chess Unit) read-only into a branch; programs read the library directly |
| mailboxes | level 4 each | message slots between machines (§8) |

## 8. Processes and nesting

- A **process** is a machine Unit. A scheduler holds several roots and runs them in
  slices. **Fork** is copying a root: *O(1)*, and parent and child share all memory until
  they write.
- **IPC** is a patch into another machine's mailbox branch, applied by the scheduler —
  the same mechanism as host events, so multi-machine runs replay exactly too.
- **Nesting (optional, phase 6):** a branch of depth M′ laid out as a machine *is* a
  machine. An instruction `STEP L, ptr` executes one instruction of the machine stored in
  that branch, giving a hypervisor in a few instructions — and the viewer can show a
  machine running inside a machine.

## 9. Toolchain

| tool | purpose |
|---|---|
| assembler `unikoodi vm asm prog.uasm -o prog.unitpack` | text → instruction words, labels, data directives (`.text "…"` emits character cells, `.word`, `.branch L`) |
| disassembler | words → listing; readable because opcodes are characters |
| `unikoodi vm run prog` | boots a machine, attaches console devices, prints output |
| `unikoodi vm trace` | per-instruction diffs (`UnitTree.diff`) as JSON lines |
| debugger | breakpoints, watch branches, step back (§6) |
| viewer integration | open a machine or snapshot: the cube shows any page; cells changed by the last slice are highlighted; the framebuffer renders as a picture |

## 10. Package layout

```
src/unikoodi/vm/
  tree.py       persistent UnitTree: interning, uniform nodes, aggregates, diff, digest
  layout.py     regions, words, levels, address <-> path, the CPU branch layout
  isa.py        op table, instruction encode/decode, operand modes
  machine.py    step, run, faults, interrupts, event log
  devices.py    console, clock, random, framebuffer, mounts, mailboxes
  pack.py       UNITPACK/1 snapshots
  asm.py        assembler and disassembler
  cli.py        `unikoodi vm …`
tests/test_vm_tree.py, test_vm_isa.py, test_vm_machine.py, test_vm_programs.py
examples/vm/    hello.uasm, fib.uasm, strings.uasm, life.uasm (framebuffer), books.uasm (mounts)
```

`tree.py` has no VM knowledge and is useful on its own (fast edits of huge Units).

## 11. Phases

| phase | deliverable | done when |
|---|---|---|
| 1 | `UnitTree` | property tests: every operation matches `Unit` on random data; `digest()` equals `Unit.digest()`; a 5¹⁴-cell empty tree costs < 1 MB |
| 2 | minimal machine | words, registers, `L S M K + - C J H`, console out, assembler; `hello.uasm` and `fib.uasm` run |
| 3 | full ISA | digit and cell ops, branch instructions with aggregates, faults; `strings.uasm` (copy / compare / allocate) |
| 4 | devices and replay | console in, clock, framebuffer, mounts, event log; a recorded run replays to the same root digest |
| 5 | snapshots and tools | `UNITPACK/1`, trace, time-travel debugger, viewer view of machines |
| 6 | processes | scheduler, fork, mailboxes; optional nested `STEP` |
| 7 | speed | a native core (e.g. Rust via PyO3) passing the same conformance programs |

The ISA in §4 becomes a frozen spec at the end of phase 3; from then on the test programs
are the conformance suite for any implementation.

## 12. Performance budget

- Each memory write rebuilds *M* (≈14) nodes; each instruction touches a handful of
  paths. A pure-Python core should reach roughly 10⁵ instructions per second — plenty for
  teaching, visualisation and small programs, not for heavy computation.
- Interning needs a weak table so unreachable snapshots are collected.
- A native core keeps the same node model (interned 5-ary nodes) and should be two to
  three orders of magnitude faster; the Python core stays as the reference.

## 13. Open decisions

| # | question | proposal |
|---|---|---|
| D1 | What is the VM for: teaching / visualisation / art, or real workloads? | teaching and visualisation first; it decides how early phase 7 comes |
| D2 | Signed numbers: 5's complement or balanced quinary (digits −2 … 2)? | 5's complement: matches the existing "count" fields; balanced quinary is more elegant (no separate sign, symmetric range) but unlike everything else in the repo |
| D3 | Word size: 25 cells (≈58 bits) or 125 cells? | 25: one instruction = one word = one depth-2 branch |
| D4 | Opcodes as readable characters or as digit codes? | characters: programs stay readable text |
| D5 | Protected regions (code read-only, devices host-owned)? | yes, as bits in the CPU branch, off by default |
| D6 | Default machine depth? | 14 (five regions of 5¹³ cells); sparse storage makes size nearly free |
| D7 | Now that cells hold any int and any word: a machine word as 25 digit cells (as above) or as one int cell, and an instruction as one word cell? | open: one cell per number makes arithmetic and storage simpler; 25 digit cells keep "an address is a path" visible cell by cell |
