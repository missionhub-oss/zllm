#include <os.h>
int phase = 0;
int accent = 0x38bdf8;
void on_init() { phase = 0; accent = 0x38bdf8; }
void on_key(int k) {
  if (k == 99) accent = (accent == 0x38bdf8) ? 0x4ade80 : 0x38bdf8;
}
void on_tick() { phase = (phase + 6) % 104; }
void on_draw() {
  int t = gpu_temp();
  int vu = vram_used();
  int vt = vram_total();
  int tps = last_tps();
  int vbar = (vt > 0) ? ((vu * 100) / vt) : 0;
  cls(0x090d14);
  box(2, 2, 124, 13, 0x131b29, accent);
  text(6, 5, "SYSMON RK3588", accent);
  box(2, 17, 60, 20, 0x0f1520, 0x243247);
  text(5, 19, "NPU C", 0x7d8ea3);
  num(5, 28, t, (t > 70) ? 0xf43f5e : 0x4ade80);
  box(65, 17, 61, 20, 0x0f1520, 0x243247);
  text(68, 19, "TOK/S", 0x7d8ea3);
  num(68, 28, tps, 0xf59e0b);
  box(2, 39, 124, 12, 0x0f1520, 0x243247);
  rect(4, 42, vbar, 6, accent);
  rect(4, 54, 120, 6, 0x162032);
  rect(4 + phase, 54, 16, 6, 0x4ade80);
}
