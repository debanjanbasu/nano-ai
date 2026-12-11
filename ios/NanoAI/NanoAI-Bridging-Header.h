#include <stdbool.h>
#include <stdint.h>

/// JSON report for one prompt (see crates/ios/src/lib.rs); free it with `nano_ai_free`.
char *nano_ai_run(const char *model_dir, const char *prompt, const char *image_path,
                   uint32_t max_tokens);
void nano_ai_free(char *report);
/// Open the engine in `model_dir` ahead of the next `nano_ai_run` call.
/// `typed` is reserved/unused: warming does not prefill any of it.
bool nano_ai_warm(const char *model_dir, const char *typed);
