#pragma once

/*
 * training_orchestrator_materials_helper.h
 * Training material besides the main story track, for the mixed training batches
 * (CONFIG_MIXED_BATCHES): story summaries (in every batch) and books (every 3rd batch).
 *
 * In every sequence the prompt is context only: gradients start at its last token (the
 * second \n), so the first trained prediction is the first token after the prompt.
 *
 * Summary tasks (stories and books use the same prompts):
 *   summary (B):          [ " su" > " " <excerpt or story> ] \n \n <summary>
 *   reverse summary (C):  [ " r" " su" > " " <summary> ] \n \n <excerpt or story>
 * Excerpt/summary combinations that don't fit in TOKENS_PER_STORY are skipped.
 *
 * Story summaries: ./summaries/story_summaries/summaries_manifest.json maps each summary file
 * (under ./summaries/story_summaries/flattenedSummaries) to its story file (`flatFile`, in the
 * story files folder passed to materialsInit); summary i belongs to story i. The pairs are
 * taken in groups of 5, all in one batch: 4 become summary sequences and 1 the reverse summary.
 * The reverse summary is a group's first pair in pass 1 over the manifest, its second pair in
 * pass 2, and so on, so every story is the reverse summary once every 5 passes.
 *
 * Books: ./tokenized_books/book_names_manifest.json lists the book folders, in the order they
 * are trained on, with the title tokens of each book's instruct prefix.
 *   A (book writing): ./tokenized_books/<book folder>/victorian_stories_%04d.json
 *       [ [ " book" > <title tokens> ] ] \n \n <excerpt>
 *   B / C (summary / reverse summary): shorter excerpts and their summaries, at the same index
 *       of ./summaries/book_summaries/flattened/<book folder>/<file> and
 *       ./summaries/book_summaries/flattenedSummaries/<book folder>/<file>. The pairs are taken
 *       in groups of 5: 4 become summary sequences (one B batch) and 1, picked with a
 *       fixed-seed random generator (the same picks in every run, different in every pass),
 *       the reverse summary sequence (the C batch after it).
 *
 * Each track (story summaries, book A, book B/C) keeps only its current file(s) loaded (in host
 * memory), loads the next one(s) when they are used up, and starts again from the beginning
 * after the last one.
 */

#include "training_orchestrator.h"  // TOKENS_PER_STORY

// The book task of a book batch, cycling round robin A, B, C.
typedef enum {
    BOOK_TASK_NONE = -1,
    BOOK_TASK_WRITING = 0,          // A: write the book excerpt (like story writing)
    BOOK_TASK_EXCERPT_SUMMARY = 1,  // B: summarize book excerpts
    BOOK_TASK_REVERSE_SUMMARY = 2   // C: write a book excerpt from its summary
} BookTask;

#define NUM_BOOK_TASKS 3

// What a material sequence trains.
typedef enum {
    MATERIAL_STORY_SUMMARY = 0,
    MATERIAL_STORY_REVERSE_SUMMARY,
    MATERIAL_BOOK_WRITING,
    MATERIAL_BOOK_SUMMARY,
    MATERIAL_BOOK_REVERSE_SUMMARY,
    NUM_MATERIAL_TASKS
} MaterialTask;

#define BOOK_SUMMARY_GROUP_SIZE 5
#define MAX_BOOK_SEQUENCES_PER_BATCH (BOOK_SUMMARY_GROUP_SIZE - 1)
#define STORY_SUMMARY_GROUP_SIZE 5
#define MAX_STORY_SUMMARY_SEQUENCES_PER_BATCH STORY_SUMMARY_GROUP_SIZE

// One training sequence (prompt + trained tokens), valid until the next call that hands out
// sequences of the same track.
typedef struct {
    MaterialTask task;
    const int* tokens;    // vocabulary indices
    int numTokens;        // prompt + trained tokens
    int leftStartIndex;   // last prompt token (the second \n): first trained position
    int rightEndIndex;    // last position that predicts a token (numTokens - 2)
    char label[192];      // where it comes from, for the logs
} MaterialSequence;

// Load the manifests (requires the vocabulary). storiesPath: folder of the story files
// (victorian_stories_%04d.json) that the story summaries refer to.
void materialsInit(const char* storiesPath);

// Free everything allocated by materialsInit() / materialsNext...().
void materialsCleanup(void);

// Short name of a material task, for the logs (e.g. "book reverse summary").
const char* materialTaskName(MaterialTask task);

// The story summary sequences of the next group: normally 4 summaries + 1 reverse summary
// (in that order); fewer for a file's last group; 0 if no story summaries are available.
int materialsNextStorySummarySequences(MaterialSequence out[MAX_STORY_SUMMARY_SEQUENCES_PER_BATCH]);

// The book sequences of a book batch: A -> 1 book excerpt; B -> the summary sequences of the
// next group of book pairs (normally 4, fewer for a file's last group); C -> the reverse
// summary sequence of that group. Returns how many were written (0 if none are available).
int materialsNextBookSequences(BookTask task, MaterialSequence out[MAX_BOOK_SEQUENCES_PER_BATCH]);
