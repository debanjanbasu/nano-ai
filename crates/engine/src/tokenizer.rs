//! Byte-level BPE tokenizer for **`Yowie-2B`** (`MCTOK\0\0\x03`).
//!
//! Runs directly from compact `MCTOK` bytes (embedded inside `yowie-2b.bin` or standalone
//! `tokenizer.bin`) instead of the ~100 MiB of heap the Hugging Face `tokenizers` crate builds
//! from `tokenizer.json`.
//!
//! The pipeline reproduces `tokenizer.json` exactly: added tokens are split out verbatim, the rest
//! is NFC-normalized, cut by Yowie's pre-tokenizer regex (hand-coded below over the same
//! Unicode classes), then merged by byte-level BPE in merge-rank order. Decoding concatenates
//! token bytes as lossy UTF-8.
//!
//! `MCTOK` layout (little-endian, every section 4-byte aligned):
//! magic `MCTOK\0\0\x03`, then `u32` counts `tokens`, `merges`, `added`, `blob_len`;
//! `[u32; 256]` token id of each byte; `[u32; tokens + 1]` offsets into the blob of token bytes;
//! the blob (padded to 4 bytes); merge keys `[[u32; 2]; merges]` (`left`, `right`) sorted;
//! merge values `[[u32; 2]; merges]` (`rank`, `merged id`); `[u32; added]` added-token ids.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::fs::File;
use std::io::Write as _;
use std::ops::Range;
use std::path::Path;
use std::sync::LazyLock;

use memmap2::{Mmap, MmapMut};
use regex_syntax::hir::{Class, HirKind};
use unicode_normalization_alignments::UnicodeNormalization;

use crate::Error;

const MAGIC_MCTOK: &[u8; 8] = b"MCTOK\0\0\x03";
const HEADER_WORDS: usize = 6; // magic (2 words) + 4 counts
/// Yowie-2B pre-tokenizer regex implemented by hand below.
const SPLIT_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const SPLIT_PATTERN_LEGACY: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    map: Mmap,
    tokens: usize,
    offsets_at: usize,
    blob_at: usize,
    keys_at: usize,
    values_at: usize,
    added_at: usize,
    merges: usize,
    added: usize,
    /// Cached `(offset, len, id)` of every added token's bytes and a first-byte -> index bucket
    /// index, built once so `encode` does not re-derive both per call.
    added_table: Vec<(usize, usize, u32)>,
    added_buckets: BTreeMap<u8, Range<usize>>,
}

#[derive(Default)]
struct BpeScratch {
    ids: Vec<u32>,
    next: Vec<usize>,
    prev: Vec<usize>,
    heap: BinaryHeap<Reverse<(u32, usize, u32)>>,
}

impl Tokenizer {
    /// Open `dir/tokenizer.bin` (raw or Zstd-compressed), building it from `dir/tokenizer.json`
    /// first when only the JSON exists (kept in memory if the directory is read-only).
    pub fn load(dir: &Path) -> crate::Result<Option<Self>> {
        let bin = dir.join("tokenizer.bin");
        let json = dir.join("tokenizer.json");
        let build_from_json = |bin: &Path, json: &Path| -> crate::Result<Self> {
            let bytes = build_binary(json)?;
            let compressed =
                zstd::stream::encode_all(bytes.as_slice(), 19).unwrap_or_else(|_| bytes.clone());
            let _ = write_atomic(bin, &compressed);
            let mut map = MmapMut::map_anon(bytes.len())?;
            map.copy_from_slice(&bytes);
            Self::from_map(map.make_read_only()?)
        };
        if !bin.is_file() {
            if !json.is_file() {
                return Ok(None);
            }
            return build_from_json(&bin, &json).map(Some);
        }
        let loaded = (|| -> crate::Result<Self> {
            #[expect(unsafe_code)]
            // SAFETY: read-only mapping of a file this process does not modify.
            let map = unsafe { Mmap::map(&File::open(&bin)?)? };
            if map.get(..4) == Some(b"\x28\xb5\x2f\xfd") {
                let decoded = crate::artifact::zstd_decompress_with_dict(&map, &[], 32 << 20)?;
                let mut anon = MmapMut::map_anon(decoded.len())?;
                anon.copy_from_slice(&decoded);
                return Self::from_map(anon.make_read_only()?);
            }
            Self::from_map(map)
        })();
        match loaded {
            Ok(tok) => Ok(Some(tok)),
            // A truncated/corrupt `tokenizer.bin` must not poison the directory forever:
            // rebuild it from `tokenizer.json` when one is available.
            Err(e) if json.is_file() => build_from_json(&bin, &json).map(Some).map_err(|_| e),
            Err(e) => Err(e),
        }
    }

    /// Compile a Hugging Face `tokenizer.json` directly into raw `MCTOK` bytes (for embedding
    /// inside a single-file model artifact such as `Yowie-2B`).
    pub fn build_binary_from_json(json_path: &Path) -> crate::Result<Vec<u8>> {
        build_binary(json_path)
    }

    /// Load a tokenizer from in-memory `MCTOK` bytes (raw or Zstd-compressed).
    pub fn from_bytes(bytes: &[u8]) -> crate::Result<Self> {
        let owned;
        let raw = if bytes.get(..4) == Some(b"\x28\xb5\x2f\xfd") {
            owned = crate::artifact::zstd_decompress_with_dict(bytes, &[], 32 << 20)?;
            owned.as_slice()
        } else {
            bytes
        };
        let mut anon = MmapMut::map_anon(raw.len())?;
        anon.copy_from_slice(raw);
        Self::from_map(anon.make_read_only()?)
    }
    fn from_map(map: Mmap) -> crate::Result<Self> {
        let bad = || Error::Tokenizer("corrupt tokenizer.bin".into());
        let words: &[u32] = bytemuck::try_cast_slice(map.get(..HEADER_WORDS * 4).ok_or_else(bad)?)
            .map_err(|_| bad())?;
        if map.get(..8) != Some(MAGIC_MCTOK.as_slice()) {
            return Err(bad());
        }
        let [tokens, merges, added, blob_len] =
            [words[2], words[3], words[4], words[5]].map(|w| w as usize);
        let offsets_at = (HEADER_WORDS + 256) * 4;
        let blob_at = offsets_at
            .checked_add(
                tokens
                    .checked_add(1)
                    .ok_or_else(bad)?
                    .checked_mul(4)
                    .ok_or_else(bad)?,
            )
            .ok_or_else(bad)?;
        let keys_at = blob_at.checked_add(blob_len).ok_or_else(bad)?;
        let values_at = keys_at
            .checked_add(merges.checked_mul(8).ok_or_else(bad)?)
            .ok_or_else(bad)?;
        let added_at = values_at
            .checked_add(merges.checked_mul(8).ok_or_else(bad)?)
            .ok_or_else(bad)?;
        let expected_len = added_at
            .checked_add(added.checked_mul(4).ok_or_else(bad)?)
            .ok_or_else(bad)?;
        if tokens == 0 || blob_len % 4 != 0 || map.len() != expected_len {
            return Err(bad());
        }
        let tok = Self {
            map,
            tokens,
            offsets_at,
            blob_at,
            keys_at,
            values_at,
            added_at,
            merges,
            added,
            added_table: Vec::new(),
            added_buckets: BTreeMap::new(),
        };
        let offsets = tok.words(tok.offsets_at, tokens + 1);
        if offsets.windows(2).any(|w| w[0] > w[1]) || offsets[tokens] as usize > blob_len {
            return Err(bad());
        }
        // Every id stored in the file must be inside the vocabulary, and merge keys
        // must be strictly sorted (the BPE lookup binary-searches them).
        if tok
            .words(HEADER_WORDS * 4, 256)
            .iter()
            .any(|&id| id as usize >= tokens)
            || tok
                .words(tok.added_at, added)
                .iter()
                .any(|&id| id as usize >= tokens)
        {
            return Err(bad());
        }
        let keys = tok.pairs(tok.keys_at);
        let values = tok.pairs(tok.values_at);
        if keys.windows(2).any(|w| w[0] >= w[1])
            || keys
                .iter()
                .any(|k| k[0] as usize >= tokens || k[1] as usize >= tokens)
            || values.iter().any(|v| v[1] as usize >= tokens)
        {
            return Err(bad());
        }
        let mut tok = tok;
        tok.build_added_table();
        Ok(tok)
    }

    /// Cache every added token's `(blob offset, byte length, id)` and bucket the entries by
    /// first byte, so `encode`'s leftmost-longest scan touches only candidates that can match.
    /// Within a bucket entries are longest-first, so the first `starts_with` hit is the longest
    /// match.
    fn build_added_table(&mut self) {
        let map_start = self.map.as_ptr() as usize;
        self.added_table = self
            .words(self.added_at, self.added)
            .iter()
            .filter_map(|&id| {
                let bytes = self.token_bytes(id);
                (!bytes.is_empty()).then(|| (bytes.as_ptr() as usize - map_start, bytes.len(), id))
            })
            .collect();
        // Longest-first within each first-byte bucket, so the first `starts_with` hit wins.
        self.added_table.sort_by(|a, b| {
            self.map[a.0]
                .cmp(&self.map[b.0])
                .then(b.1.cmp(&a.1))
                .then(a.2.cmp(&b.2))
        });
        self.added_buckets.clear();
        for (idx, &(offset, _, _)) in self.added_table.iter().enumerate() {
            let b = self.map[offset];
            let entry = self.added_buckets.entry(b).or_insert(idx..idx);
            entry.end = idx + 1;
        }
    }

    fn words(&self, at: usize, len: usize) -> &[u32] {
        // Offsets are validated in `from_map` and 4-byte aligned on a page-aligned mapping.
        bytemuck::cast_slice(&self.map[at..at + len * 4])
    }

    fn pairs(&self, at: usize) -> &[[u32; 2]] {
        bytemuck::cast_slice(&self.map[at..at + self.merges * 8])
    }

    /// UTF-8 bytes of token `id` (empty for ids outside the vocabulary).
    #[must_use]
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        let id = id as usize;
        if id >= self.tokens {
            return &[];
        }
        let offsets = self.words(self.offsets_at, self.tokens + 1);
        &self.map[self.blob_at + offsets[id] as usize..self.blob_at + offsets[id + 1] as usize]
    }

    fn merge(&self, left: u32, right: u32) -> Option<[u32; 2]> {
        let keys = self.pairs(self.keys_at);
        keys.binary_search(&[left, right])
            .ok()
            .map(|i| self.pairs(self.values_at)[i])
    }

    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut rest = text;
        // Leftmost-longest added-token match, like `tokenizers`' added vocabulary: at each
        // position, only the bucket of added tokens sharing the byte there can match, and the
        // table is sorted longest-first within that bucket.
        while let Some((start, len, id)) = (0..rest.len()).find_map(|at| {
            let first = rest.as_bytes()[at];
            self.added_buckets
                .get(&first)
                .and_then(|range| {
                    let hay = rest.as_bytes();
                    self.added_table[range.clone()]
                        .iter()
                        .find(|&(offset, len, _)| {
                            hay[at..]
                                .get(..*len)
                                .is_some_and(|window| window == &self.map[*offset..*offset + *len])
                        })
                })
                .map(|&(_, len, id)| (at, len, id))
        }) {
            let (head, tail) = rest.split_at(start);
            self.encode_plain(head, &mut ids);
            ids.push(id);
            rest = tail.split_at(len).1;
        }
        self.encode_plain(rest, &mut ids);
        ids
    }

    fn encode_plain(&self, text: &str, ids: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let mut scratch = BpeScratch::default();
        let normalized;
        let text = if text.is_ascii() {
            text
        } else {
            normalized = text.nfc().map(|(c, _)| c).collect::<String>();
            &normalized
        };
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let mut i = 0;
        while i < chars.len() {
            let end = piece_end(&chars, i);
            let from = chars[i].0;
            let to = chars.get(end).map_or(text.len(), |&(at, _)| at);
            self.bpe(&text.as_bytes()[from..to], &mut scratch, ids);
            i = end;
        }
    }

    /// Byte-level BPE: repeatedly apply the lowest-rank (then leftmost) merge, as `tokenizers` does.
    fn bpe(&self, piece: &[u8], scratch: &mut BpeScratch, out: &mut Vec<u32>) {
        let byte_ids = self.words(HEADER_WORDS * 4, 256);
        let n = piece.len();
        scratch.ids.clear();
        scratch
            .ids
            .extend(piece.iter().map(|&b| byte_ids[b as usize]));
        scratch.next.clear();
        scratch.next.extend(1..=n);
        scratch.prev.clear();
        scratch.prev.extend((0..n).map(|i| i.wrapping_sub(1)));
        scratch.heap.clear();
        for pos in 0..n.saturating_sub(1) {
            if let Some([rank, merged]) = self.merge(scratch.ids[pos], scratch.ids[pos + 1]) {
                scratch.heap.push(Reverse((rank, pos, merged)));
            }
        }
        while let Some(Reverse((_, pos, merged))) = scratch.heap.pop() {
            let right = scratch.next[pos];
            // Skip entries made stale by an earlier merge.
            if scratch.ids[pos] == u32::MAX
                || right >= n
                || self
                    .merge(scratch.ids[pos], scratch.ids[right])
                    .map(|m| m[1])
                    != Some(merged)
            {
                continue;
            }
            scratch.ids[pos] = merged;
            scratch.ids[right] = u32::MAX;
            scratch.next[pos] = scratch.next[right];
            if scratch.next[pos] < n {
                scratch.prev[scratch.next[pos]] = pos;
            }
            if let Some(&left) = scratch.prev.get(pos).filter(|&&p| p < n)
                && let Some([rank, m]) = self.merge(scratch.ids[left], merged)
            {
                scratch.heap.push(Reverse((rank, left, m)));
            }
            if scratch.next[pos] < n
                && let Some([rank, m]) = self.merge(merged, scratch.ids[scratch.next[pos]])
            {
                scratch.heap.push(Reverse((rank, pos, m)));
            }
        }
        out.extend(scratch.ids.iter().copied().filter(|&id| id != u32::MAX));
    }

    #[must_use]
    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids
            .iter()
            .flat_map(|&id| self.token_bytes(id))
            .copied()
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Append token `id` to `pending` and return the text once it ends on a whole UTF-8 sequence
    /// (the incremental decode of `tokenizers::step_decode_stream` for byte-level vocabularies).
    pub fn stream_piece(&self, pending: &mut Vec<u8>, id: u32) -> Option<String> {
        pending.extend_from_slice(self.token_bytes(id));
        let text = String::from_utf8_lossy(pending);
        if text.is_empty() || text.ends_with('\u{FFFD}') {
            return None;
        }
        let text = text.into_owned();
        pending.clear();
        Some(text)
    }
}

/// Unicode classes of the pre-tokenizer, from the same `regex-syntax` tables `fancy-regex` uses.
struct Classes {
    letter: Vec<(char, char)>,
    letter_mark: Vec<(char, char)>,
    number: Vec<(char, char)>,
    space: Vec<(char, char)>,
    /// Case-insensitive matches of the contraction letters `s t r v m l d e`.
    folds: Vec<(char, Vec<(char, char)>)>,
}

static CLASSES: LazyLock<Classes> = LazyLock::new(|| {
    let ranges =
        |pattern: &str| match regex_syntax::parse(pattern).map(regex_syntax::hir::Hir::into_kind) {
            Ok(HirKind::Class(Class::Unicode(class))) => class
                .ranges()
                .iter()
                .map(|r| (r.start(), r.end()))
                .collect(),
            _ => Vec::new(),
        };
    Classes {
        letter: ranges(r"\p{L}"),
        letter_mark: ranges(r"[\p{L}\p{M}]"),
        number: ranges(r"\p{N}"),
        space: ranges(r"\s"),
        folds: "strvmlde"
            .chars()
            .map(|c| (c, ranges(&format!("(?i:{c})"))))
            .collect(),
    }
});

fn in_ranges(ranges: &[(char, char)], c: char) -> bool {
    ranges
        .binary_search_by(|&(lo, hi)| {
            if hi < c {
                std::cmp::Ordering::Less
            } else if lo > c {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// End (char index) of the pre-tokenizer piece starting at `i`: the first alternative of
/// `SPLIT_PATTERN` that matches, with the regex's greedy/backtracking semantics resolved by hand.
fn piece_end(chars: &[(usize, char)], i: usize) -> usize {
    let cls = &*CLASSES;
    let at = |k: usize| chars.get(k).map(|&(_, c)| c);
    let letter = |c: char| in_ranges(&cls.letter, c);
    let letter_mark = |c: char| in_ranges(&cls.letter_mark, c);
    let number = |c: char| in_ranges(&cls.number, c);
    let space = |c: char| in_ranges(&cls.space, c);
    let newline = |c: char| c == '\r' || c == '\n';
    let other = |c: char| !(space(c) || letter_mark(c) || number(c));
    let run = |from: usize, pred: &dyn Fn(char) -> bool| {
        (from..chars.len())
            .find(|&k| !pred(chars[k].1))
            .unwrap_or(chars.len())
    };
    let fold = |k: usize| {
        at(k).and_then(|c| {
            cls.folds
                .iter()
                .find(|(_, r)| in_ranges(r, c))
                .map(|&(l, _)| l)
        })
    };
    let c = chars[i].1;
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if c == '\'' {
        match fold(i + 1) {
            Some('s' | 't' | 'm' | 'd') => return i + 2,
            Some('r' | 'v') if fold(i + 2) == Some('e') => return i + 3,
            Some('l') if fold(i + 2) == Some('l') => return i + 3,
            _ => {}
        }
    }
    // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if letter_mark(c) {
        return run(i, &letter_mark);
    }
    if !(newline(c) || letter(c) || number(c)) && at(i + 1).is_some_and(letter_mark) {
        return run(i + 1, &letter_mark);
    }
    // \p{N}
    if number(c) {
        return i + 1;
    }
    // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
    let symbols = if other(c) {
        Some(i)
    } else if c == ' ' && at(i + 1).is_some_and(other) {
        Some(i + 1)
    } else {
        None
    };
    if let Some(from) = symbols {
        return run(run(from, &other), &newline);
    }
    // Only whitespace is left. `\s*[\r\n]+` ends after the run's last line break.
    let end = run(i, &space);
    if let Some(last) = (i..end).rev().find(|&k| newline(chars[k].1)) {
        return last + 1;
    }
    // `\s+(?!\S)` keeps the last space for the next word; `\s+` takes a lone space.
    if end == chars.len() || end - i == 1 {
        end
    } else {
        end - 1
    }
}

fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    static TMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let (mut out, tmp) = loop {
        let tmp = path.with_extension(format!(
            "tmp.{}.{}",
            std::process::id(),
            TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
        {
            Ok(file) => break (file, tmp),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    };
    let written = (|| -> std::io::Result<()> {
        out.write_all(bytes)?;
        out.sync_all()
    })();
    drop(out);
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    match std::fs::rename(&tmp, path) {
        Ok(()) => {
            if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
                && let Ok(dir) = File::open(parent)
            {
                let _ = dir.sync_all();
            }
            Ok(())
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// GPT-2 byte-to-character map of byte-level BPE vocabularies.
fn byte_chars() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut extra = 256_u32;
    for (b, slot) in map.iter_mut().enumerate() {
        *slot = if matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF) {
            char::from(b as u8)
        } else {
            extra += 1;
            char::from_u32(extra - 1).unwrap_or('\0')
        };
    }
    map
}

/// Build `MCTOK\0\0\x03` bytes from a `Yowie-2B` Hugging Face `tokenizer.json`.
pub(crate) fn build_binary(json_path: &Path) -> crate::Result<Vec<u8>> {
    const MAX_TOKEN_ID: usize = 1 << 20;
    let bad = |what: &str| {
        Error::Tokenizer(format!(
            "{}: unsupported tokenizer ({what})",
            json_path.display()
        ))
    };
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(json_path)?)?;
    let pre = &v["pre_tokenizer"]["pretokenizers"];
    let pat = pre[0]["pattern"]["Regex"].as_str().unwrap_or("");
    let valid_pre = v["normalizer"]["type"] == "NFC"
        && (pat == SPLIT_PATTERN || pat == SPLIT_PATTERN_LEGACY)
        && pre[0]["behavior"] == "Isolated"
        && pre[1]["type"] == "ByteLevel"
        && pre[1]["use_regex"] == false
        && pre[1]["add_prefix_space"] == false;
    if !valid_pre {
        return Err(bad("pre-tokenizer/normalizer"));
    }
    let magic = MAGIC_MCTOK;
    let expected = [
        (v["model"]["type"] == "BPE", "model"),
        (v["decoder"]["type"] == "ByteLevel", "decoder"),
        (
            v["model"]["byte_fallback"] != true && v["model"]["ignore_merges"] != true,
            "merges",
        ),
    ];
    if let Some((_, what)) = expected.iter().find(|(ok, _)| !ok) {
        return Err(bad(what));
    }
    let vocab = v["model"]["vocab"]
        .as_object()
        .ok_or_else(|| bad("vocab"))?;
    let added = v["added_tokens"]
        .as_array()
        .ok_or_else(|| bad("added tokens"))?;
    let chars = byte_chars();
    let char_byte = |c: char| chars.iter().position(|&m| m == c).map(|b| b as u8);
    let mut strings: Vec<Option<String>> = Vec::new();
    // Reject absurd ids up front instead of allocating `strings` up to a hostile id.
    let mut put = |id: usize, s: &str| -> crate::Result<()> {
        if id > MAX_TOKEN_ID {
            return Err(bad("token id out of range"));
        }
        if strings.len() <= id {
            strings.resize(id + 1, None);
        }
        strings[id] = Some(s.to_owned());
        Ok(())
    };
    for (token, id) in vocab {
        put(id.as_u64().ok_or_else(|| bad("vocab id"))? as usize, token)?;
    }
    let mut added_ids = Vec::new();
    for token in added {
        let id = token["id"].as_u64().ok_or_else(|| bad("added id"))? as usize;
        put(
            id,
            token["content"]
                .as_str()
                .ok_or_else(|| bad("added content"))?,
        )?;
        added_ids.push(id as u32);
    }
    let ids: std::collections::HashMap<&str, u32> = strings
        .iter()
        .enumerate()
        .filter_map(|(id, s)| s.as_deref().map(|s| (s, id as u32)))
        .collect();
    let mut merges: Vec<([u32; 2], [u32; 2])> = Vec::new();
    for (rank, pair) in v["model"]["merges"]
        .as_array()
        .ok_or_else(|| bad("merges"))?
        .iter()
        .enumerate()
    {
        let (l, r) = match (pair[0].as_str(), pair[1].as_str(), pair.as_str()) {
            (Some(l), Some(r), _) => (l, r),
            (_, _, Some(s)) => s.split_once(' ').ok_or_else(|| bad("merge"))?,
            _ => return Err(bad("merge")),
        };
        let (Some(&li), Some(&ri), Some(&mi)) =
            (ids.get(l), ids.get(r), ids.get(format!("{l}{r}").as_str()))
        else {
            return Err(bad("merge token"));
        };
        merges.push(([li, ri], [rank as u32, mi]));
    }
    merges.sort_unstable_by_key(|m| m.0);

    let mut blob = Vec::new();
    let mut offsets = vec![0_u32];
    for s in &strings {
        let s = s.as_deref().unwrap_or("");
        // Byte-level tokens map back char by char; anything else (added tokens) is its own UTF-8.
        match s.chars().map(char_byte).collect::<Option<Vec<u8>>>() {
            Some(bytes) => blob.extend_from_slice(&bytes),
            None => blob.extend_from_slice(s.as_bytes()),
        }
        offsets.push(u32::try_from(blob.len()).map_err(|_| bad("tokenizer blob too large"))?);
    }
    blob.resize(blob.len().next_multiple_of(4), 0);
    let unk_id = v["model"]["unk_token"]
        .as_str()
        .and_then(|u| ids.get(u).copied())
        .unwrap_or(0);
    let mut out = magic.to_vec();
    if [strings.len(), merges.len(), added_ids.len(), blob.len()]
        .iter()
        .any(|&n| u32::try_from(n).is_err())
    {
        return Err(bad("tokenizer too large"));
    }
    for w in [strings.len(), merges.len(), added_ids.len(), blob.len()] {
        out.extend_from_slice(&(w as u32).to_le_bytes());
    }
    let words = |out: &mut Vec<u8>, ws: &mut dyn Iterator<Item = u32>| {
        ws.for_each(|w| out.extend_from_slice(&w.to_le_bytes()));
    };
    words(
        &mut out,
        &mut chars
            .iter()
            .map(|c| ids.get(c.to_string().as_str()).copied().unwrap_or(unk_id)),
    );
    words(&mut out, &mut offsets.into_iter());
    out.extend_from_slice(&blob);
    words(&mut out, &mut merges.iter().flat_map(|m| m.0));
    words(&mut out, &mut merges.iter().flat_map(|m| m.1));
    words(&mut out, &mut added_ids.into_iter());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tiny 4-token vocabulary: `0:"a"`, `1:"b"`, `2:"ab"`, `3:"c"`.
    fn tiny_bytes(
        byte_ids: &[u32; 256],
        keys: &[[u32; 2]],
        values: &[[u32; 2]],
        added: &[u32],
    ) -> Vec<u8> {
        let mut blob = b"ababc".to_vec();
        blob.resize(blob.len().next_multiple_of(4), 0);
        let mut out = MAGIC_MCTOK.to_vec();
        for w in [
            4_u32,
            keys.len() as u32,
            added.len() as u32,
            blob.len() as u32,
        ] {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for &w in byte_ids {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for off in [0_u32, 1, 2, 4, 5] {
            out.extend_from_slice(&off.to_le_bytes());
        }
        out.extend_from_slice(&blob);
        for pair in keys.iter().chain(values.iter()) {
            for w in pair {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        for id in added {
            out.extend_from_slice(&id.to_le_bytes());
        }
        out
    }

    fn valid_byte_ids() -> [u32; 256] {
        let mut ids = [0_u32; 256];
        ids[b'a' as usize] = 0;
        ids[b'b' as usize] = 1;
        ids[b'c' as usize] = 3;
        ids
    }

    #[test]
    fn valid_tiny_tokenizer_roundtrips() {
        let bytes = tiny_bytes(&valid_byte_ids(), &[[0, 1]], &[[0, 2]], &[]);
        let tok = Tokenizer::from_bytes(&bytes).expect("valid tiny tokenizer");
        assert_eq!(tok.encode("ab"), vec![2]);
        assert_eq!(tok.encode("abc"), vec![2, 3]);
        assert_eq!(tok.decode(&[2]), "ab");
    }

    #[test]
    fn rejects_out_of_bounds_ids_and_values() {
        // Merge value (merged id) outside the vocabulary.
        let bytes = tiny_bytes(&valid_byte_ids(), &[[0, 1]], &[[0, 99]], &[]);
        assert!(Tokenizer::from_bytes(&bytes).is_err());
        // Merge key component outside the vocabulary.
        let bytes = tiny_bytes(&valid_byte_ids(), &[[0, 99]], &[[0, 2]], &[]);
        assert!(Tokenizer::from_bytes(&bytes).is_err());
        // Byte id outside the vocabulary.
        let mut ids = valid_byte_ids();
        ids[b'a' as usize] = 99;
        let bytes = tiny_bytes(&ids, &[[0, 1]], &[[0, 2]], &[]);
        assert!(Tokenizer::from_bytes(&bytes).is_err());
        // Added-token id outside the vocabulary.
        let bytes = tiny_bytes(&valid_byte_ids(), &[[0, 1]], &[[0, 2]], &[99]);
        assert!(Tokenizer::from_bytes(&bytes).is_err());
    }

    #[test]
    fn rejects_unsorted_merge_keys() {
        let bytes = tiny_bytes(&valid_byte_ids(), &[[1, 2], [0, 1]], &[[0, 3], [1, 2]], &[]);
        assert!(Tokenizer::from_bytes(&bytes).is_err());
    }
}
