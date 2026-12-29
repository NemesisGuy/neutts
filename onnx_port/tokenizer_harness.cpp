// Tokenizer-only native reference: loads neurun::UnigramTokenizer from the
// backbone GGUF and prints encode() ids for each argument string (one per line,
// space-separated). Used to verify onnx_port SPM extraction token-for-token.
//
// Build: added as CMake target tokenizer-harness in the fork (NEUTTS_DECODER_HARNESS).
// Usage: tokenizer-harness <backbone.gguf> <text...>

#include "neurun/gguf_file.h"
#include "neurun/unigram_tokenizer.h"

#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s backbone.gguf <text...>\n", argv[0]);
        return 2;
    }
    neurun::UnigramTokenizer tok;
    tok.load(neurun::GgufFile::from_file(argv[1]), "minitts.spm.");
    // Words may also come from a UTF-8 file (argv mangles non-ASCII on Windows):
    // if argv[2] == "@file", remaining args are ignored and lines are read from argv[3].
    std::vector<std::string> words;
    if (argc > 3 && std::string(argv[2]) == "@file") {
        FILE * f = std::fopen(argv[3], "rb");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[3]); return 3; }
        char buf[4096];
        while (std::fgets(buf, sizeof buf, f)) {
            std::string line(buf);
            while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
            if (!line.empty()) words.push_back(line);
        }
        std::fclose(f);
    }
    for (int i = 2; i < argc; ++i) {
        if (std::string(argv[2]) == "@file") break;
        words.push_back(argv[i]);
    }
    for (const std::string & text : words) {
        const auto ids = tok.encode(text);
        std::printf("%s\t", text.c_str());
        for (size_t j = 0; j < ids.size(); ++j) {
            if (j) std::printf(" ");
            std::printf("%d", ids[j]);
        }
        std::printf("\n");
    }
    return 0;
}
