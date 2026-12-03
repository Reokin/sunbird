//! The chat bar's button row, where `phoenix.ui.addComposerButton` draws.

use crate::{
   Found,
   index::{
      Index,
      Isa,
      Native,
      Op,
      Step,
      Value,
      flow::{
         Regs,
         Val,
         walk,
      },
   },
   locate::{
      CodePatch,
      clears,
   },
   one,
};

/// The chat bar's button row render, the one function loading the gift
/// button wrapper's `gift-button.wrap` element id.
///
/// It takes five arguments and returns its `AnyElement` through the return
/// slot on every desktop.
pub fn composer_buttons(ix: &Index<'_>) -> Found<usize> {
   ix.literal(b"gift-button.wrap")
      .one("composer buttons")
      .map(|func| func.start)
}

/// The branch that leaves the composer's Nitro gift button out, and the
/// patch jumping there unconditionally.
///
/// After the `gift-button.wrap` id, the button's block stores `Some` (`1`) in
/// an `Option` and jumps past the `None` store, a zero stored to the stack
/// (build 2383 reloads a register between the store and the jump). The first
/// branch to just before that store skips the button, or a consecutive guard
/// branch to the same target when the first cannot be patched in one word. On
/// x86 it is a `jcc rel32`, patched to `nop; jmp` with the same displacement,
/// its two opcode bytes in one word so the rewrite is one atomic store.
pub fn composer_gift(ix: &Index<'_>) -> Found<CodePatch> {
   /// How many steps after the id the `Some` store comes.
   const BLOCK: usize = 128;
   /// How far before the `None` store the skipped button may end.
   const SKIP: usize = 0x20;
   /// How many steps after the `Some` store its jump may come.
   const GAP: usize = 3;
   // Windows build gb71ec80 pools the id without a NUL, so `literal` misses it.
   let ids = ix
      .text(b"gift-button.wrap")
      .into_iter()
      .flat_map(|text| ix.loads_of(text..text + 1))
      .map(|(site, _)| site)
      .collect::<Vec<_>>();
   let id = one("gift button id", &ids)?;
   let func = ix
      .function(id)
      .ok_or("gift button has no function bounds")?;
   let steps = func.steps();
   let mut regs = Vec::<Regs>::with_capacity(steps.len());
   walk(ix.isa, &steps, |_, _, before| regs.push(*before));
   let at = steps
      .iter()
      .position(|step| step.at == id)
      .ok_or("gift button id not decoded")?;
   let stores_one = |index: usize| {
      match steps[index].op {
         Op::Store {
            value: Value::Imm(1),
            size: 8,
            ..
         } => true,
         Op::Store {
            value: Value::Reg(reg),
            size: 8,
            ..
         } => regs[index][usize::from(reg)] == Val::Imm(1),
         _ => false,
      }
   };
   let after = (at..steps.len().min(at + BLOCK).saturating_sub(1))
      .find_map(|index| {
         let next = steps[index + 1..]
            .iter()
            .take(GAP)
            .find(|step| matches!(step.op, Op::Jump(_) | Op::Call(_) | Op::Branch(_)))?;
         match next.op {
            Op::Jump(after) if stores_one(index) => Some(after),
            _ => None,
         }
      })
      .ok_or("gift button stores no Some")?;
   let none = steps
      .iter()
      .position(|step| step.at + usize::from(step.len) == after)
      .filter(|&index| {
         let (base, size) = match steps[index].op {
            Op::Store {
               value, base, size, ..
            } if value == Value::Imm(0) || Some(value) == ix.isa.zero().map(Value::Reg) => {
               (base, size)
            },
            _ => {
               let Some((base, _, size)) = clears(ix, &steps[index]) else {
                  return false;
               };
               (base, size)
            },
         };
         size == 8 && matches!(regs[index][usize::from(base)], Val::Stack(_))
      })
      .map(|index| steps[index].at)
      .ok_or_else(|| format!("gift button jumps to {after:#x}, after no None store"))?;
   let (first, target) = steps
      .iter()
      .enumerate()
      .take_while(|(_, step)| step.at < none)
      .find_map(|(index, step)| {
         match step.op {
            Op::Branch(target) if (none.saturating_sub(SKIP)..=none).contains(&target) => {
               Some((index, target))
            },
            _ => None,
         }
      })
      .ok_or_else(|| format!("no branch skips the gift button before {none:#x}"))?;
   skip_patch(ix, &steps, first, target, none)
}

/// Patches the guard branch at `steps[first]` to jump unconditionally to
/// `target`, or a following guard branch to the same `target` when the first
/// cannot be patched in one word and only side-effect-free checks without
/// incoming jumps sit between them.
fn skip_patch(
   ix: &Index<'_>,
   steps: &[Step],
   first: usize,
   target: usize,
   none: usize,
) -> Found<CodePatch> {
   let mut err = match patch_branch(ix, steps[first].at, target) {
      Ok(patch) => return Ok(patch),
      Err(err) => err,
   };
   let targeted = |at: usize| {
      steps
         .iter()
         .any(|step| matches!(step.op, Op::Branch(to) | Op::Jump(to) if to == at))
   };
   for step in steps[first + 1..].iter().take_while(|step| step.at < none) {
      if targeted(step.at) {
         break;
      }
      if step.op == Op::Branch(target) {
         match patch_branch(ix, step.at, target) {
            Ok(patch) => return Ok(patch),
            Err(next) => err = next,
         }
      } else if !is_pure_check(step) {
         break;
      }
   }
   Err(err)
}

/// A patch rewriting the conditional branch at `site` into an unconditional
/// jump to `target` in one aligned word.
fn patch_branch(ix: &Index<'_>, site: usize, target: usize) -> Found<CodePatch> {
   if let Isa::X86_64 { .. } = ix.isa {
      if !matches!(ix.image.read(site, 2), Some(&[0x0F, 0x80..=0x8F])) || site % 8 == 7 {
         return Err(format!(
            "the gift button branch at {site:#x} is no patchable jne"
         ));
      }
      return CodePatch::at(ix, site, &[0x90, 0xE9]);
   }
   let delta = target.cast_signed() - site.cast_signed();
   if delta % 4 != 0 || !(-(1 << 27)..(1 << 27)).contains(&delta) {
      return Err(format!("gift button branch at {site:#x} out of B range"));
   }
   #[expect(
      clippy::cast_possible_truncation,
      clippy::cast_sign_loss,
      reason = "checked 26-bit signed word offset"
   )]
   let jump = 0x1400_0000 | (((delta >> 2) as u32) & 0x03FF_FFFF);
   CodePatch::at(ix, site, &jump.to_le_bytes())
}

/// Whether `step` only reads or compares without memory writes, stack moves, or
/// control flow, so falling through it to a second guard branch has no effect.
const fn is_pure_check(step: &Step) -> bool {
   if step.writeback.is_some() {
      return false;
   }
   match step.op {
      Op::Load { .. }
      | Op::LoadIndexed { .. }
      | Op::LoadPair { .. }
      | Op::Global { store: false, .. }
      | Op::Addr { .. }
      | Op::Offset { .. }
      | Op::Imm { .. }
      | Op::Move { .. }
      | Op::Cmp { .. }
      | Op::CmpMem { .. }
      | Op::TestMem { .. } => true,
      Op::Other => {
         step.writes == 0
            && matches!(
               step.native,
               Native::X86(iced_x86::Mnemonic::Test | iced_x86::Mnemonic::Cmp)
            )
      },
      _ => false,
   }
}
