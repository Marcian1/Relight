// Reads one RAW photo from standard input and writes it developed to standard output:
// a line "RELIGHT-RAW <width> <height>\n", then 16-bit RGB pixels. Used for files rawpy cannot decode yet.
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#include <new>
#include <vector>
#include "libraw/libraw.h"

static int run()
{
  _setmode(_fileno(stdin), _O_BINARY);
  _setmode(_fileno(stdout), _O_BINARY);
  std::vector<unsigned char> file;
  std::vector<unsigned char> part(1 << 20);
  for (size_t n; (n = fread(part.data(), 1, part.size(), stdin)) > 0;)
    file.insert(file.end(), part.begin(), part.begin() + n);

  static LibRaw raw;
  raw.imgdata.params.use_camera_wb = 1; // the same settings Relight gives rawpy
  raw.imgdata.params.output_bps = 16;
  int e = raw.open_buffer(file.data(), file.size());
  if (e == LIBRAW_SUCCESS) e = raw.unpack();
  if (e == LIBRAW_SUCCESS && raw.error_count()) e = LIBRAW_DATA_ERROR; // damaged: unpack() would hand back noise
  if (e == LIBRAW_SUCCESS) e = raw.dcraw_process();
  libraw_processed_image_t *im = e == LIBRAW_SUCCESS ? raw.dcraw_make_mem_image(&e) : nullptr;
  if (!im || im->type != LIBRAW_IMAGE_BITMAP || im->colors != 3 || im->bits != 16)
  {
    fprintf(stderr, "%s", e == LIBRAW_SUCCESS ? "unexpected picture type" : libraw_strerror(e));
    return 1;
  }
  printf("RELIGHT-RAW %d %d\n", im->width, im->height);
  size_t done = fwrite(im->data, 1, im->data_size, stdout);
  fflush(stdout);
  return done == im->data_size ? 0 : 2;
}

int main()
{
  try { return run(); }
  catch (...) { fprintf(stderr, "out of memory or damaged file"); return 3; }
}
