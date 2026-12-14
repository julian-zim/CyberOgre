# 2026-12-14 — Five sender labels for obfuscated exports

- Updated the previously untracked Signal export obfuscator to generate five random sender labels per run. Each original sender keeps a label across messages. When an export has more than five senders, additional senders share a randomly selected label.
- Verified the normal obfuscator command on synthetic data with more and fewer than five senders. Checked repeated senders, blank sender fields, masking of other fields, and preservation of the previous output after a malformed record.
- Built a dataset from the obfuscated output, confirmed it contained five participant labels, and verified that the local tokenizer could encode a sample with supervised reply tokens. Compilation and whitespace checks passed.

## Reaction authors and quoted replies

- Confirmed that Signal Export serializes reactions as name and emoji pairs. Reaction authors now share the same five labels as message authors. The quote field contains text without a separate reply-target author, so quote and message text continue to be masked.
- Verified matching labels for authors and reactors, including references before a sender's first message, reaction-only authors, the five-label cap, text masking, and dataset compatibility. Malformed reaction entries still preserve the previous output.
