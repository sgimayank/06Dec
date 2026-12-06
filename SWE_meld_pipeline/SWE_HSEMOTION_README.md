# SWE MELD HSEmotion Per-Frame Feature Archive — README

## What this archive is

Per-frame deep visual emotion features for correct-speaker face crops of the
MELD dataset, extracted with a modified HSEmotion network (EfficientNet-B0
backbone trained on AffectNet, `enet_b0_8_best_vgaf_embed`). Unlike typical
pipelines that pool over time at extraction, **per-frame sequences are
stored** so any temporal pooling (mean, TF-IDF, attention, transformer)
can be computed later without re-extraction.

## Files

```
SWE_hsemotion_seq_{train,dev,test}.npz    per-split merged features
features/hsemotion/{split}/NNNN.npz       per-dialogue shards (same layout,
                                          pre-merge; useful for parallelism)
code/                                     the exact extraction pipeline
README.md                                 this file
MANIFEST.txt                              audit + pipeline git commit
```

## npz layout — READ THIS BEFORE USE

Frame-level arrays are concatenated across all utterances; per-utterance
boundaries are given by `offsets`:

```
per-utterance arrays (length U):
    dia_id, utt_id, orig_utt_id   int32    utterance identity (orig = original
                                           MELD id before realignment)
    emotion, speaker              str      labels/speakers from realigned csv
    offsets                       int64[U+1]  frame boundaries

per-frame arrays (length F = offsets[-1]):
    emb        fp16 [F, 1280]   penultimate embedding, per frame
    probs      fp16 [F, 8]      softmax emotion probs, per frame
    frame_idx  int32 [F]        frame number in the REALIGNED utterance video
                                (~24 fps native; crops were taken at stride 5,
                                so effective sampling is ~5 fps / 200 ms)

classes: ['Anger','Contempt','Disgust','Fear','Happiness','Neutral',
          'Sadness','Surprise']   (note: NOT the MELD label set — these are
          HSEmotion's AffectNet heads; see caveats)
```

### Reconstructing one utterance

```python
z = np.load('SWE_hsemotion_seq_train.npz')
i = 0                                    # utterance index
s, e = z['offsets'][i], z['offsets'][i+1]
emb_seq   = z['emb'][s:e].astype(np.float32)    # [T, 1280]
probs_seq = z['probs'][s:e].astype(np.float32)  # [T, 8]
times     = z['frame_idx'][s:e] / 23.976        # seconds approx
print(z['emotion'][i], z['speaker'][i])

# mean-pooled embedding (the classic baseline):
emb_mean = emb_seq.mean(0)
# TF-IDF / attention / max pooling: compute from probs_seq as desired
```

## Extraction provenance

- crops: tight correct-speaker bboxes, stride 5 (~5 fps), see faces archive
- inference: onnxruntime CUDA, fp32 batched (128), ImageNet normalization,
  resize 224x224; softmax applied to logits before storage
- cap: utterances longer than 64 crop-frames (~13 s) are truncated to the
  first 64 frames
- embeddings stored in fp16 (halves size, negligible precision loss for
  downstream pooling); cast to fp32 before use

## Caveats — methodological

1. **Emotion-supervised pretraining**: HSEmotion was trained on AffectNet
   emotion labels. These features are transfer learning, not leakage (no
   MELD overlap), but papers/theses using them should disclose that the
   channel is emotion-pretrained — see project docs for the clean-arm/
   supervised-arm experimental split.
2. HSEmotion's 8 classes do not align 1:1 with MELD's 7 labels (Contempt vs
   MELD's disgust/fear etc.). Use probs as features, not as label proxies.
3. MELD license inherited — research use only.
