/**
 * A temporary drive letter for the few tests that need a real drive root (`D:\`).
 *
 * A directory junction or a short folder is not a substitute here: those tests check what the app does with a
 * *whole drive* (`D:\` becomes `D:\Strata`), and `parse('C:\\link').root` is still `C:\`, so a junction never
 * reaches that rule. `subst` (DefineDosDevice) is the only unelevated way to give a folder a letter on Windows.
 *
 * A sandbox or policy can refuse it. `subst` can also exit 0 while mapping nothing, so a file written through
 * the letter is what proves the map. When no letter can be mapped the caller gets `{ ok: false, reason }` and
 * skips with that sentence: an environment that cannot map a drive has not tested the whole-drive rule.
 */
import { execFileSync } from 'node:child_process';
import { existsSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const LETTERS = 'QRSTUVWXYZ'.split('');
const rootOf = letter => `${letter}:\\`;
const TIMEOUT_MS = 10000;
/* A refused mapping API is not a busy letter: one answer is enough, and retrying ten letters would multiply the wait.
   0xFFFFFFFF is what a sandboxed `subst` returns here; a missing program and a hang are just as final. */
const refused = error => error.code === 'ENOENT' || error.signal != null || error.status === -1 || error.status === 0xFFFFFFFF;

/**
 * Map `directory` to a free letter and prove the mapping with a probe file.
 * Returns `{ ok: true, letter, root, release }`, or `{ ok: false, reason }` when this environment cannot map one.
 */
export function mapVirtualDrive(directory, { platform = process.platform, command = 'subst', run = execFileSync } = {}) {
  if (platform !== 'win32') return { ok: false, reason: 'a temporary drive letter is a Windows concept' };
  const why = error => error.code === 'ENOENT' ? `${command} is not available`
    : error.signal != null ? `${command} did not answer within ${TIMEOUT_MS / 1000} s`
    : Number.isInteger(error.status) ? `${command} exited with ${error.status}` : error.message;
  let reason = 'every letter from Q: to Z: is already in use';
  for (const letter of LETTERS) {
    if (existsSync(rootOf(letter))) continue;
    const probe = `.strata-drive-probe-${process.pid}-${Date.now()}`;
    const target = join(directory, probe);
    let mapped = false;
    try {
      run(command, [`${letter}:`, directory], { stdio: 'pipe', timeout: TIMEOUT_MS, windowsHide: true });
      mapped = true;
      // `subst` has been seen to return success without creating the drive; write through the letter to know.
      writeFileSync(target, '');
      if (!existsSync(join(rootOf(letter), probe))) throw Object.assign(new Error('the drive letter did not appear'), { code: 'ENODRIVE' });
    } catch (error) {
      // A refused mapping maps nothing, so do not ask the same refused API to unmap it (that would double the wait).
      if (mapped || existsSync(rootOf(letter))) { try { run(command, [`${letter}:`, '/D'], { stdio: 'pipe', timeout: TIMEOUT_MS, windowsHide: true }); } catch { /* nothing was mapped */ } }
      rmSync(target, { force: true });
      reason = `${letter}: could not be mapped (${why(error)})`;
      if (refused(error)) break;
      continue;
    }
    rmSync(target, { force: true });
    let released = false;
    return {
      ok: true,
      letter,
      root: rootOf(letter),
      release() {
        if (released) return;
        released = true;
        try { run(command, [`${letter}:`, '/D'], { stdio: 'pipe', timeout: TIMEOUT_MS, windowsHide: true }); } catch { /* already gone */ }
      },
    };
  }
  return { ok: false, reason: `this environment cannot map a temporary drive letter (${reason})` };
}
