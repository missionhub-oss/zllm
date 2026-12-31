#include <os.h>
int pad_x = 52;
int bx = 64;
int by = 40;
int bdx = 2;
int bdy = -2;
int score = 0;
int bricks[3][8];
void on_init() {
  int r, c;
  pad_x = 52; bx = 64; by = 40; bdx = 2; bdy = -2; score = 0;
  for (r = 0; r < 3; r++)
    for (c = 0; c < 8; c++)
      bricks[r][c] = 1;
}
void on_key(int k) {
  if (k == 97 && pad_x > 4) pad_x -= 6;
  if (k == 100 && pad_x < 100) pad_x += 6;
}
void on_tick() {
  bx += bdx; by += bdy;
  if (bx <= 2 || bx >= 123) bdx = -bdx;
  if (by <= 10) bdy = -bdy;
  if (by >= 54 && bx >= pad_x && bx <= pad_x + 24) { bdy = -2; score += 5; }
  if (by > 61) { by = 40; bdy = -2; }
  if (by >= 12 && by < 27) {
    int r = (by - 12) / 5;
    int c = (bx - 4) / 15;
    if (r >= 0 && r < 3 && c >= 0 && c < 8 && bricks[r][c]) {
      bricks[r][c] = 0; bdy = -bdy; score += 10;
    }
  }
  if (bx < pad_x + 12 && pad_x > 4) pad_x -= 2;
  else if (bx > pad_x + 12 && pad_x < 100) pad_x += 2;
}
void on_draw() {
  int r, c;
  cls(0x0b0618);
  text(4, 1, "ARKANOID", 0xff2a9d);
  num(96, 1, score, 0x00ffaa);
  for (r = 0; r < 3; r++) {
    int col = (r == 0) ? 0xff2a9d : ((r == 1) ? 0x00f0ff : 0xfacc15);
    for (c = 0; c < 8; c++) {
      if (bricks[r][c]) rect(4 + c * 15, 12 + r * 5, 13, 4, col);
    }
  }
  rect(pad_x, 56, 24, 4, 0x00f0ff);
  rect(bx, by, 3, 3, 0xffffff);
}
