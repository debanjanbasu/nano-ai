#pragma once
#include <stdbool.h>
#include <stdint.h>
// JSON report for one prompt (see crates/ios/src/lib.rs); free it with `yowie_free`.
char *yowie_run(const char *model_dir, const char *prompt, const char *image_path);
void yowie_free(char *report);
// Open the engine in `model_dir` ahead of the next `yowie_run` call.
bool yowie_warm(const char *model_dir);
