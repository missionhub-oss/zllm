#include <os.h>
void on_draw() {
  int denom = 0;
  int bar = 100 / denom;
  cls(0x090d14);
  rect(10, 20, bar, 12, 0x4ade80);
}
