// vk-serve.cpp - the protocol serve/server.py speaks: one command per line, one answer line per command.
//
// READY / INFO / T / PP / DONE are what the server parses; the field layout of DONE is the released engine's, because
// serve/server.py indexes into it positionally.
#include "vk-serve.h"

#include "vk-sve.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace strata {
namespace {

std::atomic<bool> g_quit{false};

std::vector<std::string> split_words(const std::string & line, size_t from) {
    std::vector<std::string> parts;
    size_t i = from;
    while (i <= line.size()) {
        const size_t j = line.find(' ', i);
        if (j == std::string::npos) {
            parts.push_back(line.substr(i));
            break;
        }
        parts.push_back(line.substr(i, j - i));
        i = j + 1;
        if (i > line.size()) break;
    }
    return parts;
}

std::string first_word(const std::string & line) {
    const size_t j = line.find(' ');
    return j == std::string::npos ? line : line.substr(0, j);
}

// Prompt tokens per read between two batch steps.  The released engine reads 32 at a time so that the slots already in
// flight keep their cadence while a request is admitted.  On this machine that is a loss: a prefill pass streams the
// whole dense set (3.06 GiB of weights) whatever its size, so a prompt read in two chunks reads those weights twice.
// Measured at 48 tokens on 4 slots: whole prompt 9.17 s of wall time, 32-token chunks 11.23 s, for the same 64 tokens
// (section 20.47).  The default is therefore one read; STRATA_VK_PREFILL_CHUNK=N turns the pipelined reader on.
int prefill_chunk() {
    static const int n = [] {
        const char * e = std::getenv("STRATA_VK_PREFILL_CHUNK");
        int v = 0;
        if (e != nullptr) parse_int(e, v);
        return v > 0 ? v : (1u << 20u);
    }();
    return n;
}

void emit_slot_events(const std::vector<Engine::SlotEvent> & events, bool stream);

namespace {

// The picture records the front end hands over on a GENI line (port/docs/features/VISION.md): one self-describing
// record per picture, concatenated so one request's pictures travel as one file.  The engine reads them, never the
// projector: serve/server.py runs strata-vision and sends the path.  The record layout is in vk-sve.h.
struct SveRecord {
    int n_tokens = 0;
    int n_embd = 0;
    int nx = 0;                 // the picture's token grid; 0 for a record written for a text-only model
    int ny = 0;
    int pos_type = (int) sve::kPosScalar;
    uint64_t key = 0;           // of the record's own bytes, unless the front end's image key replaces it
    std::vector<float> embd;
};

uint64_t hash_bytes(const void * data, size_t n) {
    const unsigned char * p = static_cast<const unsigned char *>(data);
    uint64_t h = 1469598103934665603ull;   // FNV-1a
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ull;
    }
    return h;
}

bool read_sve(const std::string & path, std::vector<SveRecord> & out, std::string & err) {
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "cannot read " + path;
        return false;
    }
    for (;;) {
        uint32_t head[4] = {};
        if (std::fread(head, sizeof(head), 1, f) != 1) break;              // end of file: all records read
        if (head[0] != sve::kMagic) {
            err = "not a picture embeddings file";
            std::fclose(f);
            return false;
        }
        SveRecord rec;
        rec.n_tokens = (int) head[1];
        rec.n_embd   = (int) head[2];
        if (rec.n_tokens <= 0 || rec.n_embd <= 0 || rec.n_tokens > (1u << 20u) || rec.n_embd > (1u << 20u)) {
            err = "the picture record is not a sane size";
            std::fclose(f);
            return false;
        }
        if ((head[3] & sve::kFlagGrid) != 0) {
            // Version 2: the decoder grid, which an M-RoPE model cannot place its rows without.
            uint32_t ext[4] = {};
            if (std::fread(ext, sizeof(ext), 1, f) != 1) {
                err = "the picture record is truncated";
                std::fclose(f);
                return false;
            }
            if (ext[0] != sve::kVersion) {
                err = "the picture record is version " + std::to_string(ext[0]) + "; this engine reads " +
                      std::to_string(sve::kVersion);
                std::fclose(f);
                return false;
            }
            rec.nx       = (int) ext[1];
            rec.ny       = (int) ext[2];
            rec.pos_type = (int) ext[3];
            if (rec.nx <= 0 || rec.ny <= 0 ||
                (uint64_t) rec.nx * (uint64_t) rec.ny != (uint64_t) rec.n_tokens) {
                err = "the picture grid " + std::to_string(rec.nx) + "x" + std::to_string(rec.ny) +
                      " does not hold its " + std::to_string(rec.n_tokens) + " rows";
                std::fclose(f);
                return false;
            }
            if (rec.pos_type != (int) sve::kPosScalar && rec.pos_type != (int) sve::kPosMrope) {
                err = "the picture record has an unknown position type " + std::to_string(rec.pos_type);
                std::fclose(f);
                return false;
            }
        }
        rec.embd.resize((size_t) rec.n_tokens * (size_t) rec.n_embd);
        if (std::fread(rec.embd.data(), sizeof(float), rec.embd.size(), f) != rec.embd.size()) {
            err = "the picture record is truncated";
            std::fclose(f);
            return false;
        }
        rec.key = hash_bytes(rec.embd.data(), rec.embd.size() * sizeof(float));
        out.push_back(std::move(rec));
    }
    std::fclose(f);
    if (out.empty()) {
        err = "the embeddings file holds no picture";
        return false;
    }
    return true;
}

// `img_keys=hex[,hex...]` in a GENI request's key words: one key per picture, in the prompt's order.  serve/server.py
// sends each picture's normalized-bytes hash, so a cached picture is kept only when the request names the same picture.
// An older front end sends none, and then the record's own bytes stand in for the key.
std::vector<uint64_t> parse_img_keys(const std::string & keys) {
    std::vector<uint64_t> out;
    const std::string needle = "img_keys=";
    size_t at = 0;
    if (keys.compare(0, needle.size(), needle) == 0) {
        at = needle.size();
    } else {
        const size_t found = keys.find(" " + needle);
        if (found == std::string::npos) return out;
        at = found + 1 + needle.size();
    }
    const size_t end = keys.find(' ', at);
    const std::string list = keys.substr(at, end == std::string::npos ? std::string::npos : end - at);
    size_t i = 0;
    while (i <= list.size()) {
        const size_t j = list.find(',', i);
        const std::string one = list.substr(i, j == std::string::npos ? std::string::npos : j - i);
        if (one.empty() || one.size() > 16 ||
            one.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos) {
            return std::vector<uint64_t>();   // a key this engine cannot read: match pictures by their bytes
        }
        out.push_back(std::strtoull(one.c_str(), nullptr, 16));
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return out;
}

// A picture is a run of `pad` whose length is the record's n_tokens, in the order the front end wrote the records (the
// same order the prompt lists the pictures).  Anything else is refused: a picture whose rows cannot be found would be
// read as text, which is worse than an error.
bool find_image_spans(const std::vector<llama_token> & ids, int pad, const std::vector<SveRecord> & recs,
                      int n_embd, int n_pos_per_embd, const std::vector<uint64_t> & keys,
                      std::vector<Engine::ImageSpan> & spans, std::string & err) {
    const bool keyed = keys.size() == recs.size();
    size_t want = 0;
    for (int i = 0; i < (int) ids.size() && want < recs.size();) {
        if ((int) ids[(size_t) i] != pad) {
            ++i;
            continue;
        }
        int j = i;
        while (j < (int) ids.size() && (int) ids[(size_t) j] == pad) ++j;
        const int run = j - i;
        const SveRecord & rec = recs[want];
        if (run != rec.n_tokens) {
            err = "the prompt has a picture of " + std::to_string(run) + " rows where the encoder wrote " +
                  std::to_string(rec.n_tokens);
            return false;
        }
        if (rec.n_embd != n_embd) {
            err = "the picture embeddings are " + std::to_string(rec.n_embd) + " wide, the model " +
                  std::to_string(n_embd);
            return false;
        }
        if (n_pos_per_embd > 1 && rec.pos_type != (int) sve::kPosMrope) {
            // A record from an older build has no grid.  Four positions per row can be invented, but the y/x would be
            // wrong, which is the undefined-position read this path had; refusing says so instead.
            err = "the picture record has no image grid, which this M-RoPE model needs; re-encode the picture";
            return false;
        }
        Engine::ImageSpan span;
        span.pos      = i;
        span.n_tokens = rec.n_tokens;
        span.embd     = rec.embd.data();
        span.nx       = rec.nx;
        span.ny       = rec.ny;
        span.pos_type = rec.pos_type;
        span.key      = keyed ? keys[want] : rec.key;
        spans.push_back(span);
        ++want;
        i = j;
    }
    if (want != recs.size()) {
        err = "the prompt has " + std::to_string(want) + " picture(s) where the encoder wrote " +
              std::to_string(recs.size());
        return false;
    }
    return true;
}

}  // namespace

// GENI <max_new>[ key=value]* <embeddings file> <ids>: the pictures' rows come in as embeddings, everything else is the
// GEN request.  Without --mmproj the engine says it reads text only, which is what it does.
void handle_geni(Engine & engine, const std::string & line) {
    const std::vector<std::string> parts = split_words(line, 5);
    if (parts.size() < 3) {
        out_line("ERR malformed GENI");
        return;
    }
    int max_new = 0;
    parse_int(parts[0].c_str(), max_new);
    max_new = std::max(0, max_new);

    std::string keys;
    size_t p = 1;
    for (; p + 1 < parts.size() && parts[p].find('=') != std::string::npos; ++p) keys += " " + parts[p];
    const std::string & emb_path = parts[p];
    std::string id_text;
    for (size_t q = p + 1; q < parts.size(); ++q) {
        if (!id_text.empty()) id_text += ' ';
        id_text += parts[q];
    }
    const std::vector<llama_token> ids = parse_ids(id_text);
    if (ids.empty()) {
        out_line("ERR empty prompt");
        return;
    }
    if (engine.mmproj().empty() && !engine.vision_enabled()) {
        out_line("ERR this engine reads text only: start it with --vision (and --mmproj) to read pictures");
        return;
    }
    const int pad = engine.image_pad_token();
    if (pad < 0) {
        out_line("ERR this model has no picture placeholder token to put a picture in");
        return;
    }

    std::vector<SveRecord> recs;
    std::string err;
    if (!read_sve(emb_path, recs, err)) {
        out_line("ERR " + err);
        return;
    }
    // The front end's picture keys (serve/server.py's `strata_img_keys`): one per picture, in prompt order.  They let a
    // reused prefix keep a picture's rows only when it is the same picture; without them the record's bytes are the key.
    const std::vector<uint64_t> img_keys = parse_img_keys(keys);
    if (!img_keys.empty() && img_keys.size() != recs.size()) {
        logf("[strata-vk] GENI: %zu image key(s) for %zu picture(s); matching pictures by their bytes\n",
             img_keys.size(), recs.size());
    }
    std::vector<Engine::ImageSpan> spans;
    if (!find_image_spans(ids, pad, recs, engine.n_embd(), engine.n_pos_per_embd(), img_keys, spans, err)) {
        out_line("ERR " + err);
        return;
    }

    logf("[strata-vk] GENI %d tokens, prompt %zu, %zu picture(s), placeholder %d%s\n", max_new, ids.size(), spans.size(), pad,
         keys.c_str());
    Engine::clear_stop();
    const bool stream = keys.find("stream=0") == std::string::npos;
    const Stats st = engine.generate(ids, max_new, keys,
        [stream](llama_token id) {
            if (stream) out_line("GEN " + std::to_string(id));
            return true;
        }, true, spans);

    char buf[512];
    std::snprintf(buf, sizeof(buf), "DONE %d %d %.3f %.3f %s %d %d %d 0 0 0 0 0.0 %d 0",
                  st.generated, st.prompt_tokens, st.prompt_ms, st.decode_ms, st.finish.c_str(),
                  st.accepted, st.drafted, st.reused, st.prompt_tokens - st.reused);
    out_line(buf);
}

void handle_gen(Engine & engine, const std::string & line) {
    // GEN <max_new>[ key=value]* <ids>: the keys are space-separated `name=value` words and the ids are
    // COMMA-separated, so the first word without '=' starts the ids and every following word belongs to them.
    const std::vector<std::string> parts = split_words(line, 4);
    if (parts.empty()) {
        out_line("ERR malformed GEN");
        return;
    }
    int max_new = 0;
    parse_int(parts[0].c_str(), max_new);
    max_new = std::max(0, max_new);

    std::string keys, id_text;
    size_t p = 1;
    for (; p < parts.size() && parts[p].find('=') != std::string::npos; ++p) keys += " " + parts[p];
    for (; p < parts.size(); ++p) {
        if (!id_text.empty()) id_text += ' ';
        id_text += parts[p];
    }

    const std::vector<llama_token> ids = parse_ids(id_text);
    if (ids.empty()) {
        out_line("ERR empty prompt");
        return;
    }
    if (max_new == 0) {
        out_line("DONE 0 " + std::to_string(ids.size()) + " 0.000 0.000 stop 0 0 0 0 0 0 0 0.0 0 0");
        return;
    }

    logf("[strata-vk] GEN %d tokens, prompt %zu%s\n", max_new, ids.size(), keys.c_str());
    // STRATA_VK_DUMP_IDS=1: the prompt as ids, so a wrong answer can be blamed on the rendered prompt (detokenise
    // it with `strata-vk --detok --tokens ...`) instead of guessed at.
    if (std::getenv("STRATA_VK_DUMP_IDS") != nullptr) {
        std::string got;
        for (size_t i = 0; i < ids.size() && i < 160; ++i) { got += (i ? "," : "") + std::to_string((int) ids[i]); }
        logf("[strata-vk] prompt ids: %s\n", got.c_str());
    }
    Engine::clear_stop();
    // One `GEN <id>` per token, because the app paints the answer as it arrives: a summary-only reply would leave the
    // panel empty until the whole answer was finished.  `stream=0` turns it off for a caller that wants only the summary.
    const bool stream = keys.find("stream=0") == std::string::npos;
    const Stats st = engine.generate(ids, max_new, keys,
        [stream](llama_token id) {
            if (stream) out_line("GEN " + std::to_string(id));
            return true;
        }, true);

    char buf[512];
    std::snprintf(buf, sizeof(buf), "DONE %d %d %.3f %.3f %s %d %d %d 0 0 0 0 0.0 %d 0",
                  st.generated, st.prompt_tokens, st.prompt_ms, st.decode_ms, st.finish.c_str(),
                  st.accepted, st.drafted, st.reused, st.prompt_tokens - st.reused);
    out_line(buf);
    logf("[strata-vk] prompt %d tokens = %d reused + %d read in %.0f ms (%.1f tok/s), %d generated in %.0f ms "
         "(%.1f tok/s)%s\n",
         st.prompt_tokens, st.reused, st.prompt_tokens - st.reused, st.prompt_ms,
         st.prompt_ms > 0 ? (st.prompt_tokens - st.reused) * 1000.0 / st.prompt_ms : 0.0,
         st.generated, st.decode_ms,
         st.decode_ms > 0 ? st.generated * 1000.0 / st.decode_ms : 0.0,
         st.drafted > 0 ? (" [" + std::to_string(st.accepted) + "/" + std::to_string(st.drafted) + " drafts kept]").c_str() : "");
    Engine::clear_stop();
}

// BGEN <slot> <max_new>[ key=value]* <ids>: the same admission the released engine gives a batch slot.  The prompt is
// read into that slot's own sequence, the first token is answered as `T`, the admission ends with `DONE` and `BADM`
// says whether the slot goes on; every token after the first arrives as `BT <slot> <id>` from the shared step.
void handle_bgen(Engine & engine, const std::string & line, bool stream) {
    const std::vector<std::string> parts = split_words(line, 5);
    if (parts.size() < 2) {
        out_line("ERR malformed BGEN");
        return;
    }
    int slot = 0, max_new = 0;
    parse_int(parts[0].c_str(), slot);
    parse_int(parts[1].c_str(), max_new);
    max_new = std::max(0, max_new);

    std::string keys, id_text;
    size_t p = 2;
    for (; p < parts.size() && parts[p].find('=') != std::string::npos; ++p) keys += " " + parts[p];
    for (; p < parts.size(); ++p) {
        if (!id_text.empty()) id_text += ' ';
        id_text += parts[p];
    }
    const std::vector<llama_token> ids = parse_ids(id_text);
    if (ids.empty()) {
        out_line("ERR empty prompt");
        return;
    }
    if (max_new == 0) {
        out_line("DONE 0 " + std::to_string(ids.size()) + " 0.000 0.000 stop 0 0 0 0 0 0 0 0.0 0 0");
        out_line("BADM " + std::to_string(slot) + " 0");
        return;
    }

    Engine::SlotAdmit ad = engine.slot_begin(slot, ids, max_new, keys);
    if (!ad.ok) {
        // The server reads this as "try another slot" and falls back to a solo GEN after BGEN_REFUSALS_MAX refusals.
        out_line("ERR BGEN: " + ad.error);
        return;
    }
    logf("[strata-vk] BGEN slot %d: %d tokens, prompt %zu%s\n", slot, max_new, ids.size(), keys.c_str());
    // The prompt is read a chunk at a time, and a batch step runs between chunks: otherwise the read is wall time no
    // other request can use.  `PP` is the progress line the server already parses for a solo prompt read.
    int read = 0;
    int n = 0;
    const int chunk = prefill_chunk();
    // A prompt that fits one read is admitted with no step in between: alternating a prefill-shaped batch with a
    // step-shaped one is what made the step itself slower here (781 to 1193 ms, section 20.47).
    const bool pipelined = chunk < (int) ids.size();
    while ((n = engine.slot_prefill_chunk(slot, chunk)) > 0) {
        read += n;
        char pp[96];
        std::snprintf(pp, sizeof(pp), "PP %d %d 1 1", read, (int) ids.size());
        out_line(pp);
        if (pipelined && engine.slot_active() > 0) {
            std::vector<Engine::SlotEvent> events;
            engine.slot_step(events);
            emit_slot_events(events, stream);
        }
    }
    if (!engine.slot_admit_report(slot, ad) || !ad.ok) {
        out_line("ERR BGEN: " + ad.error);
        return;
    }
    out_line("T " + std::to_string((int) ad.first));
    char buf[512];
    // The field layout of the solo `DONE`: generated, prompt tokens, prompt ms, decode ms, finish, traffic, reused.
    std::snprintf(buf, sizeof(buf), "DONE 1 %d %.3f 0.000 %s 0 0 0 0 0 0 0 0.0 %d 0", (int) ids.size(), ad.pp_ms,
                  ad.eog ? "stop" : "length", (int) ids.size());
    out_line(buf);
    out_line("BADM " + std::to_string(slot) + " " + (ad.continues ? "1" : "0"));
    if (!ad.continues) {
        out_line("BDONE " + std::to_string(slot) + " 1 " + (ad.eog ? "stop" : "length") + " 0.0");
    }
}

// One `BT` (and, when it ends, a `BDONE`) per slot that moved.  The produced count includes the admission's token, as
// the released engine's does, so a slot with max_new 1 reports 1.
void emit_slot_events(const std::vector<Engine::SlotEvent> & events, bool stream) {
    for (const Engine::SlotEvent & e : events) {
        if (stream && e.fresh) out_line("BT " + std::to_string(e.slot) + " " + std::to_string((int) e.tok));
        if (e.done) {
            out_line("BDONE " + std::to_string(e.slot) + " " + std::to_string(e.produced) + " " +
                     (e.eog ? "stop" : "length") + " 0.0");
        }
    }
}

} // namespace

void CommandQueue::push(std::string line) {
    {
        std::lock_guard<std::mutex> lock(mu_);
        q_.push_back(std::move(line));
    }
    cv_.notify_one();
}

bool CommandQueue::pop(std::string & out, int timeout_ms) {
    std::unique_lock<std::mutex> lock(mu_);
    if (!cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] { return !q_.empty() || closed_; })) {
        return false;
    }
    if (q_.empty()) return false;
    out = std::move(q_.front());
    q_.pop_front();
    return true;
}

void CommandQueue::close() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        closed_ = true;
    }
    cv_.notify_all();
}

bool CommandQueue::closed() const {
    std::lock_guard<std::mutex> lock(mu_);
    return closed_;
}

bool quit_requested() { return g_quit.load(); }

void start_stdin_reader(CommandQueue & q) {
    std::thread([&q] {
        // A 32K-token prompt is a few hundred KB of ids on one line, so the line is accumulated rather than read
        // into a fixed buffer (MSVC has no getline).
        std::string line;
        char buf[65536];
        while (std::fgets(buf, sizeof(buf), stdin) != nullptr) {
            line += buf;
            if (line.empty() || line.back() != '\n') continue;
            while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
            if (line == "STOP") {
                Engine::request_stop();
            } else if (line == "QUIT" || line == "EXIT") {
                g_quit.store(true);
                q.push(line);
                break;
            } else {
                q.push(line);
            }
            line.clear();
        }
        // End of input is not a request to stop: the lines already read are still commands to answer.  Closing the
        // queue lets serve() drain it and then end, which is what the app sees when it closes the engine's stdin.
        q.close();
    }).detach();
}

int serve(Engine & engine, CommandQueue & q) {
    // READY comes last: the app waits for it with a timeout, and the INFO lines fill the Monitor.
    const int slots = engine.parallel_slots();
    out_line("INFO " + engine.describe());
    // `batch_slots` is what the server reads to decide whether it may send BGEN at all: 0 (or absent) means it keeps
    // one request per engine, which is what every build before --parallel did.
    out_line("INFO batch_slots=" + std::to_string(slots >= 2 ? slots : 0));
    out_line("READY " + std::to_string(engine.n_ctx()) + " stop");

    logf("[strata-vk] serve: %d request slot%s, %d tokens of cache each\n", slots, slots == 1 ? "" : "s",
         slots >= 2 ? engine.slot_ctx() : engine.n_ctx());

    std::string line;
    std::vector<Engine::SlotEvent> events;
    bool stream_slots = true;   // a `stream=0` BGEN turns the per-token lines off for the request it admits
    while (true) {
        // While a slot is live the queue is polled, not waited on: a BGEN that arrived during the last step is admitted
        // now, and then this step carries the new slot too.  A command always wins over a step, so a STOP or a new
        // request never waits for the batch.
        const bool busy = engine.slot_active() > 0;
        if (q.pop(line, busy ? 0 : 200)) {
            const std::string cmd = first_word(line);
            if (cmd == "QUIT" || cmd == "EXIT") {
                break;
            } else if (cmd == "GEN") {
                // A solo request while slots are live: drain them first, so the answer cannot interleave with their
                // tokens on the same stdout.
                while (engine.slot_active() > 0) {
                    engine.slot_step(events);
                    emit_slot_events(events, stream_slots);
                }
                handle_gen(engine, line);
            } else if (cmd == "BGEN" && slots >= 2) {
                stream_slots = line.find("stream=0") == std::string::npos;
                handle_bgen(engine, line, stream_slots);
            } else if (cmd == "BGEN") {
                out_line("ERR this engine runs one request at a time (no batch slots)");
            } else if (cmd == "BSTOP") {
                const std::vector<std::string> f = split_words(line, 6);
                int slot = 0;
                if (!f.empty() && parse_int(f[0].c_str(), slot)) engine.slot_stop(slot);
            } else if (cmd == "GENI" || cmd == "BGENI") {
                if (cmd == "GENI") {
                handle_geni(engine, line);
            } else {
                // A picture needs the embedding path the GENI request carries; a batch slot sends text only.
                out_line("ERR pictures are not supported on a batch slot; send them one request at a time");
            }
            } else if (cmd == "VRAM") {
                out_line("VRAM expert_slots=0 expert_cache_mib=0 vram_free_mib=0");
            } else if (cmd == "SAVE" || cmd == "RESTORE") {
                out_line("ERR disk sessions are not supported by the Vulkan engine");
            } else if (cmd == "INFO") {
                out_line("INFO " + engine.describe());
            } else if (cmd == "STOP") {
                Engine::request_stop();
            } else if (!line.empty()) {
                out_line("ERR unknown command " + line.substr(0, 32));
            }
            continue;
        }
        if (engine.slot_active() > 0) {
            engine.slot_step(events);
            emit_slot_events(events, stream_slots);
            continue;
        }
        if (q.closed()) break;     // stdin ended and every command it carried has been answered
    }
    return 0;
}

} // namespace strata

