#include <os.h>
int ang = 0;
int vx[8] = { -1, 1, 1, -1, -1, 1, 1, -1 };
int vy[8] = { -1, -1, 1, 1, -1, -1, 1, 1 };
int vz[8] = { -1, -1, -1, -1, 1, 1, 1, 1 };
int e0[12] = { 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3 };
int e1[12] = { 1, 2, 3, 0, 5, 6, 7, 4, 4, 5, 6, 7 };
void draw_cube(int scale, int a, int col) {
  int px[8];
  int py[8];
  int sa = sin256(a);
  int ca = cos256(a);
  int sb = sin256(a / 2);
  int cb = cos256(a / 2);
  int i;
  for (i = 0; i < 8; i++) {
    int x = vx[i] * scale;
    int y = vy[i] * scale;
    int z = vz[i] * scale;
    int x1 = (x * ca - z * sa) / 256;
    int z1 = (x * sa + z * ca) / 256;
    int y2 = (y * cb - z1 * sb) / 256;
    int z2 = (y * sb + z1 * cb) / 256 + 64;
    if (z2 < 16) z2 = 16;
    px[i] = 64 + (x1 * 48) / z2;
    py[i] = 32 + (y2 * 48) / z2;
  }
  for (i = 0; i < 12; i++) {
    line(px[e0[i]], py[e0[i]], px[e1[i]], py[e1[i]], col);
  }
}
void on_init() { ang = 12; }
void on_tick() { ang = (ang + 5) & 255; }
void on_draw() {
  cls(0x090d14);
  draw_cube(18, ang, 0x22d3ee);
  draw_cube(9, (256 - ang * 2) & 255, 0xfacc15);
  text(4, 2, "CUBE3D", 0x38bdf8);
}
