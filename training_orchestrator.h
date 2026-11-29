#pragma once

#include "network_meta.h"  // For maxL

// Maximum number of stories that can be loaded at once (one story file; the files in
// ../tokenizedStories2 hold up to 1000 stories, larger files are truncated with a warning)
#define MAX_TRAINING_STORIES 1010
// Number of tokens stored per story slot (max story length)
// We load a number of tokens 1 longer than maxL so we'd have a prediction to make when standing at the maxL'th token
#define TOKENS_PER_STORY (maxL + 1)
// Padding token index (~)
#define PADDING_TOKEN_INDEX 72

// Time spent getting training data ready (mixed batches), for the logs: reading, parsing and
// tokenizing data files (including copying a story file to the GPU, also counted on its own),
// and copying host-held sequences to the GPU one at a time.
typedef struct {
    int filesLoaded;
    double fileLoadSeconds;
    double storyFileGpuCopySeconds;
    long long sequencesUploaded;
    double sequenceUploadSeconds;
} DataLoadTiming;

extern DataLoadTiming dataLoadTiming;

// Monotonic wall-clock time in seconds (for measuring durations).
double wallClockSeconds(void);

// Run the training loop
// This function iterates through all tokenized story files (victorian_stories_XXXX.json),
// loads them to GPU memory, and processes them in batches. With CONFIG_MIXED_BATCHES
// (network_meta.h), batches mix stories with story summaries and book material
// (see runMixedBatchTrainingLoop in training_orchestrator.cu).
// Returns: 0 on success, non-zero on failure
int runTrainingLoop(void);

