/*
 * training_orchestrator_materials_helper.cu
 * Story summaries and book material for the mixed training batches (CONFIG_MIXED_BATCHES).
 * See training_orchestrator_materials_helper.h for the data layout and ordering.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cJSON/cJSON.h"
#include "load_model.h"   // vocabLookup
#include "training_orchestrator.h"
#include "training_orchestrator_instruct_helper.h"
#include "training_orchestrator_materials_helper.h"

// ============================================================================
// CONFIGURATION
// ============================================================================

#define STORY_SUMMARIES_PATH "./summaries/story_summaries"
#define STORY_SUMMARIES_MANIFEST_PATH STORY_SUMMARIES_PATH "/summaries_manifest.json"
#define STORY_SUMMARIES_DIR "flattenedSummaries"

#define TOKENIZED_BOOKS_PATH "./tokenized_books"
#define BOOK_MANIFEST_PATH TOKENIZED_BOOKS_PATH "/book_names_manifest.json"

#define BOOK_SUMMARIES_PATH "./summaries/book_summaries"
#define BOOK_SUMMARY_EXCERPTS_DIR "flattened"
#define BOOK_SUMMARY_SUMMARIES_DIR "flattenedSummaries"

// Seed for picking each book group's reverse-summary (C) pair: the same picks in every
// training run, different picks in every pass over the books.
#define BOOK_SUMMARY_RANDOM_SEED 20261129ULL

// Capacity for one book's instruct prefix ([ [ " book" > <title> ] ] \n \n).
#define BOOK_MAX_INSTRUCT_TOKENS 64

// Prompt tokens around the content of the longest summary-task prompt ([ " r" " su" > " " ... ] \n \n).
#define SUMMARY_PROMPT_OVERHEAD_TOKENS 8

// ============================================================================
// SHARED HELPERS
// ============================================================================

static char* readWholeFile(const char* path) {
    FILE* file = fopen(path, "rb");
    if (!file) {
        return nullptr;
    }
    fseek(file, 0, SEEK_END);
    long fileSize = ftell(file);
    fseek(file, 0, SEEK_SET);
    if (fileSize < 0) {
        fclose(file);
        return nullptr;
    }
    char* buffer = (char*)malloc((size_t)fileSize + 1);
    if (!buffer) {
        fclose(file);
        return nullptr;
    }
    size_t readCount = fread(buffer, 1, (size_t)fileSize, file);
    buffer[readCount] = '\0';
    fclose(file);
    return buffer;
}

// Reads a JSON file; returns nullptr if it is missing or not of the expected kind.
static cJSON* readJsonFile(const char* path, bool expectArray) {
    char* jsonContent = readWholeFile(path);
    if (!jsonContent) {
        return nullptr;
    }
    cJSON* root = cJSON_Parse(jsonContent);
    free(jsonContent);
    if (!root || (expectArray ? !cJSON_IsArray(root) : !cJSON_IsObject(root))) {
        printf("Warning: '%s' is not a JSON %s, skipping.\n", path, expectArray ? "array" : "object");
        if (root) cJSON_Delete(root);
        return nullptr;
    }
    return root;
}

// Converts one token-string array to vocabulary indices (malloc'd). Returns nullptr if it
// is empty or contains a token missing from the vocabulary.
static int* tokenArrayToIndices(cJSON* tokenArray, int* numTokensOut) {
    int numTokens = (tokenArray && cJSON_IsArray(tokenArray)) ? cJSON_GetArraySize(tokenArray) : 0;
    if (numTokens <= 0) {
        return nullptr;
    }
    int* tokens = (int*)malloc((size_t)numTokens * sizeof(int));
    for (int t = 0; t < numTokens; t++) {
        cJSON* tokenItem = cJSON_GetArrayItem(tokenArray, t);
        tokens[t] = (tokenItem && cJSON_IsString(tokenItem)) ? vocabLookup(tokenItem->valuestring) : -1;
        if (tokens[t] < 0) {
            free(tokens);
            return nullptr;
        }
    }
    *numTokensOut = numTokens;
    return tokens;
}

static void recordFileLoad(double startSeconds) {
    dataLoadTiming.filesLoaded++;
    dataLoadTiming.fileLoadSeconds += wallClockSeconds() - startSeconds;
}

// Token lists (excerpts) of one file, with their index in the file.
typedef struct {
    int** tokens;
    int* lengths;
    int* itemIndices;
    int count;
} TokenListSet;

static void freeTokenListSet(TokenListSet* set) {
    for (int i = 0; i < set->count; i++) {
        free(set->tokens[i]);
    }
    free(set->tokens);
    free(set->lengths);
    free(set->itemIndices);
    memset(set, 0, sizeof(*set));
}

// Excerpt (or story) / summary pairs of one file pair, with their index in the files.
typedef struct {
    int** excerpts;
    int* excerptLengths;
    int** summaries;
    int* summaryLengths;
    int* itemIndices;
    int count;
} PairSet;

static void freePairSet(PairSet* set) {
    for (int i = 0; i < set->count; i++) {
        free(set->excerpts[i]);
        free(set->summaries[i]);
    }
    free(set->excerpts);
    free(set->excerptLengths);
    free(set->summaries);
    free(set->summaryLengths);
    free(set->itemIndices);
    memset(set, 0, sizeof(*set));
}

// Loads the pairs (excerpt i, summary i) of two files into `set` (replacing its contents),
// skipping pairs that are empty, have tokens missing from the vocabulary or don't fit in
// TOKENS_PER_STORY together with the prompt. Returns -1 if either file is missing,
// otherwise the number of usable pairs; *skippedOut receives the number of skipped pairs.
static int loadPairSet(PairSet* set, const char* excerptsPath, const char* summariesPath,
                       bool warnOnCountMismatch, int* skippedOut) {
    cJSON* excerptsRoot = readJsonFile(excerptsPath, true);
    cJSON* summariesRoot = excerptsRoot ? readJsonFile(summariesPath, true) : nullptr;
    if (!excerptsRoot || !summariesRoot) {
        if (excerptsRoot) {
            printf("Warning: '%s' has no matching '%s', skipping.\n", excerptsPath, summariesPath);
            cJSON_Delete(excerptsRoot);
        }
        return -1;
    }

    int numExcerpts = cJSON_GetArraySize(excerptsRoot);
    int numSummaries = cJSON_GetArraySize(summariesRoot);
    int numInFiles = numExcerpts < numSummaries ? numExcerpts : numSummaries;
    if (warnOnCountMismatch && numExcerpts != numSummaries) {
        printf("Warning: '%s' has %d excerpts but '%s' has %d summaries; using the first %d pairs.\n",
               excerptsPath, numExcerpts, summariesPath, numSummaries, numInFiles);
    }

    freePairSet(set);
    size_t capacity = (size_t)(numInFiles > 0 ? numInFiles : 1);
    set->excerpts = (int**)calloc(capacity, sizeof(int*));
    set->excerptLengths = (int*)calloc(capacity, sizeof(int));
    set->summaries = (int**)calloc(capacity, sizeof(int*));
    set->summaryLengths = (int*)calloc(capacity, sizeof(int));
    set->itemIndices = (int*)calloc(capacity, sizeof(int));

    int skipped = 0;
    for (int p = 0; p < numInFiles; p++) {
        int excerptLength = 0;
        int summaryLength = 0;
        int* excerpt = tokenArrayToIndices(cJSON_GetArrayItem(excerptsRoot, p), &excerptLength);
        int* summary = tokenArrayToIndices(cJSON_GetArrayItem(summariesRoot, p), &summaryLength);
        if (!excerpt || !summary ||
            excerptLength + summaryLength + SUMMARY_PROMPT_OVERHEAD_TOKENS > TOKENS_PER_STORY) {
            free(excerpt);
            free(summary);
            skipped++;
            continue;
        }
        set->excerpts[set->count] = excerpt;
        set->excerptLengths[set->count] = excerptLength;
        set->summaries[set->count] = summary;
        set->summaryLengths[set->count] = summaryLength;
        set->itemIndices[set->count] = p;
        set->count++;
    }
    cJSON_Delete(excerptsRoot);
    cJSON_Delete(summariesRoot);
    *skippedOut = skipped;
    return set->count;
}

// Builds a summary (reverse = false) or reverse summary (reverse = true) sequence from pair
// `pair` of `set` into `buffer` (TOKENS_PER_STORY ints).
static void buildSummaryTaskSequence(const PairSet* set, int pair, bool reverse, MaterialTask task,
                                     int* buffer, MaterialSequence* out) {
    const int* prompt = reverse ? set->summaries[pair] : set->excerpts[pair];
    int promptLength = reverse ? set->summaryLengths[pair] : set->excerptLengths[pair];
    const int* target = reverse ? set->excerpts[pair] : set->summaries[pair];
    int targetLength = reverse ? set->excerptLengths[pair] : set->summaryLengths[pair];

    int numPromptTokens = instructBuildSummaryTaskTokens(reverse, prompt, promptLength, buffer, TOKENS_PER_STORY);
    memcpy(buffer + numPromptTokens, target, (size_t)targetLength * sizeof(int));

    out->task = task;
    out->tokens = buffer;
    out->numTokens = numPromptTokens + targetLength;
    out->leftStartIndex = numPromptTokens - 1;
    out->rightEndIndex = out->numTokens - 2;
}

// splitmix64: small, fast and fully determined by its seed.
static unsigned long long nextRandom(unsigned long long* state) {
    unsigned long long z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

const char* materialTaskName(MaterialTask task) {
    switch (task) {
        case MATERIAL_STORY_SUMMARY:         return "story summary";
        case MATERIAL_STORY_REVERSE_SUMMARY: return "story reverse summary";
        case MATERIAL_BOOK_WRITING:          return "book writing";
        case MATERIAL_BOOK_SUMMARY:          return "book summary";
        case MATERIAL_BOOK_REVERSE_SUMMARY:  return "book reverse summary";
        default:                             return "?";
    }
}

// ============================================================================
// STORY SUMMARIES
// ============================================================================

typedef struct {
    char* summaryFile;  // relative to STORY_SUMMARIES_PATH/STORY_SUMMARIES_DIR (manifest key)
    char* storyFile;    // story file name in the story files folder (manifest "flatFile")
} StorySummaryEntry;

static char* g_storiesPath = nullptr;
static StorySummaryEntry* g_storySummaryEntries = nullptr;
static int g_numStorySummaryEntries = 0;

static int g_storySummaryEntry = -1;   // manifest entry of the loaded files (-1 = none yet)
static int g_storySummaryPass = 1;
static bool g_storySummariesAvailable = false;
static PairSet g_storyPairs = {};
static int g_storyNextGroupStart = 0;
static int g_storySummarySequences[MAX_STORY_SUMMARY_SEQUENCES_PER_BATCH][TOKENS_PER_STORY];

static int loadStorySummaryEntry(int entryIndex) {
    const StorySummaryEntry* entry = &g_storySummaryEntries[entryIndex];
    char storiesPath[512];
    char summariesPath[512];
    snprintf(storiesPath, sizeof(storiesPath), "%s/%s", g_storiesPath, entry->storyFile);
    snprintf(summariesPath, sizeof(summariesPath), "%s/%s/%s", STORY_SUMMARIES_PATH, STORY_SUMMARIES_DIR, entry->summaryFile);

    double start = wallClockSeconds();
    int skipped = 0;
    int loaded = loadPairSet(&g_storyPairs, storiesPath, summariesPath, false, &skipped);
    if (loaded < 0) {
        printf("Warning: Story summaries: '%s' or '%s' not found, skipping.\n", summariesPath, storiesPath);
        return -1;
    }
    recordFileLoad(start);
    printf("Story summaries: loaded %d story/summary pairs from %s + %s (pass %d, %d skipped, took %.0f ms)\n",
           loaded, entry->summaryFile, entry->storyFile, g_storySummaryPass, skipped,
           (wallClockSeconds() - start) * 1000.0);
    return loaded;
}

// Loads the next manifest entry with at least one usable pair (wrapping around to the first
// entry after the last one). Returns false if no entry has a usable pair.
static bool advanceStorySummaryEntry(void) {
    for (int tried = 0; tried < g_numStorySummaryEntries; tried++) {
        g_storySummaryEntry++;
        if (g_storySummaryEntry == g_numStorySummaryEntries) {
            g_storySummaryEntry = 0;
            g_storySummaryPass++;
            printf("Story summaries: all summary files done, starting pass %d from the first one.\n", g_storySummaryPass);
        }
        if (loadStorySummaryEntry(g_storySummaryEntry) > 0) {
            g_storyNextGroupStart = 0;
            return true;
        }
    }
    return false;
}

int materialsNextStorySummarySequences(MaterialSequence out[MAX_STORY_SUMMARY_SEQUENCES_PER_BATCH]) {
    if (!g_storySummariesAvailable) {
        return 0;
    }
    if (g_storyNextGroupStart >= g_storyPairs.count && !advanceStorySummaryEntry()) {
        printf("Warning: No usable story/summary pairs found; story summary slots stay empty from now on.\n");
        freePairSet(&g_storyPairs);
        g_storySummariesAvailable = false;
        return 0;
    }

    int groupStart = g_storyNextGroupStart;
    int groupSize = g_storyPairs.count - groupStart;
    if (groupSize > STORY_SUMMARY_GROUP_SIZE) {
        groupSize = STORY_SUMMARY_GROUP_SIZE;
    }
    g_storyNextGroupStart += groupSize;

    // The reverse summary moves one place along the group with every pass; the summary
    // sequences are listed first.
    int reverseOffset = (g_storySummaryPass - 1) % groupSize;
    int count = 0;
    for (int wantReverse = 0; wantReverse <= 1; wantReverse++) {
        for (int offset = 0; offset < groupSize; offset++) {
            bool reverse = (offset == reverseOffset);
            if (reverse != (wantReverse == 1)) {
                continue;
            }
            int pair = groupStart + offset;
            MaterialSequence* seq = &out[count];
            buildSummaryTaskSequence(&g_storyPairs, pair, reverse,
                                     reverse ? MATERIAL_STORY_REVERSE_SUMMARY : MATERIAL_STORY_SUMMARY,
                                     g_storySummarySequences[count], seq);
            snprintf(seq->label, sizeof(seq->label), "Story %s: %s story %d (pass %d)",
                     reverse ? "C (reverse summary)" : "B (summary)",
                     g_storySummaryEntries[g_storySummaryEntry].storyFile,
                     g_storyPairs.itemIndices[pair], g_storySummaryPass);
            count++;
        }
    }
    return count;
}

static void storySummariesInit(void) {
    cJSON* root = readJsonFile(STORY_SUMMARIES_MANIFEST_PATH, false);
    if (!root) {
        printf("Warning: Story summaries manifest not found at '%s'; story summary slots stay empty.\n",
               STORY_SUMMARIES_MANIFEST_PATH);
        return;
    }
    int numEntries = cJSON_GetArraySize(root);
    g_storySummaryEntries = (StorySummaryEntry*)calloc((size_t)(numEntries > 0 ? numEntries : 1), sizeof(StorySummaryEntry));
    g_numStorySummaryEntries = 0;
    for (cJSON* entry = root->child; entry != nullptr; entry = entry->next) {
        cJSON* flatFile = cJSON_GetObjectItemCaseSensitive(entry, "flatFile");
        if (!entry->string || !flatFile || !cJSON_IsString(flatFile)) {
            printf("Warning: Story summaries manifest entry '%s' has no flatFile, skipping.\n",
                   entry->string ? entry->string : "?");
            continue;
        }
        g_storySummaryEntries[g_numStorySummaryEntries].summaryFile = strdup(entry->string);
        g_storySummaryEntries[g_numStorySummaryEntries].storyFile = strdup(flatFile->valuestring);
        g_numStorySummaryEntries++;
    }
    cJSON_Delete(root);
    g_storySummariesAvailable = g_numStorySummaryEntries > 0;
    printf("Story summaries: %d summary files in '%s' (stories from '%s')\n",
           g_numStorySummaryEntries, STORY_SUMMARIES_MANIFEST_PATH, g_storiesPath);
}

// ============================================================================
// BOOKS
// ============================================================================

typedef struct {
    char* folder;  // folder under TOKENIZED_BOOKS_PATH / the book summary dirs (manifest key)
    char* name;    // display name (manifest "name")
    int instructTokens[BOOK_MAX_INSTRUCT_TOKENS];
    int numInstructTokens;
} BookInfo;

static BookInfo* g_books = nullptr;
static int g_numBooks = 0;

// Position in the books: the loaded file is (bookIndex, fileIndex); fileIndex == 0 means
// nothing has been loaded yet, so the first file read is the first book's file 1, and
// fileIndex == -1 marks the track as having no usable data.
typedef struct {
    int bookIndex;
    int fileIndex;
    int pass;
    const char* materialName;  // for log messages
} BookFileCursor;

// Loads file `fileIndex` of book `bookIndex`. Returns -1 if the file does not exist (or
// cannot be read), otherwise the number of usable items in it.
typedef int (*LoadBookFileFn)(int bookIndex, int fileIndex, int pass);

// Move `cursor` to the next file with at least one usable item: the next file of the
// current book, else the first file of the next book (wrapping around to the first book
// after the last one). Returns false if no book has a usable item.
static bool advanceToNextBookFile(BookFileCursor* cursor, LoadBookFileFn loadFile) {
    int bookIndex = cursor->bookIndex;
    int fileIndex = cursor->fileIndex + 1;
    int booksMovedPast = 0;

    while (true) {
        int loaded = loadFile(bookIndex, fileIndex, cursor->pass);
        if (loaded > 0) {
            cursor->bookIndex = bookIndex;
            cursor->fileIndex = fileIndex;
            return true;
        }
        if (loaded == 0) {
            fileIndex++;  // file exists but has no usable item
            continue;
        }

        if (fileIndex == 1) {
            printf("Warning: %s: no files found for book '%s'.\n", cursor->materialName, g_books[bookIndex].folder);
        }
        if (++booksMovedPast > g_numBooks) {
            return false;
        }
        bookIndex++;
        fileIndex = 1;
        if (bookIndex == g_numBooks) {
            bookIndex = 0;
            cursor->pass++;
            printf("%s: all books done, starting pass %d from the first book.\n", cursor->materialName, cursor->pass);
        }
    }
}

// ---------------- A: book excerpts ----------------

static BookFileCursor g_excerptCursor = {0, 0, 1, "Books"};
static TokenListSet g_excerpts = {};
static int g_nextExcerpt = 0;
static int g_bookSequences[MAX_BOOK_SEQUENCES_PER_BATCH][TOKENS_PER_STORY];

static int loadBookFile(int bookIndex, int fileIndex, int pass) {
    char filePath[512];
    snprintf(filePath, sizeof(filePath), "%s/%s/victorian_stories_%04d.json",
             TOKENIZED_BOOKS_PATH, g_books[bookIndex].folder, fileIndex);
    double start = wallClockSeconds();
    cJSON* root = readJsonFile(filePath, true);
    if (!root) {
        return -1;
    }

    freeTokenListSet(&g_excerpts);
    g_nextExcerpt = 0;
    int numInFile = cJSON_GetArraySize(root);
    size_t capacity = (size_t)(numInFile > 0 ? numInFile : 1);
    g_excerpts.tokens = (int**)calloc(capacity, sizeof(int*));
    g_excerpts.lengths = (int*)calloc(capacity, sizeof(int));
    g_excerpts.itemIndices = (int*)calloc(capacity, sizeof(int));

    int skipped = 0;
    for (int e = 0; e < numInFile; e++) {
        int numTokens = 0;
        int* tokens = tokenArrayToIndices(cJSON_GetArrayItem(root, e), &numTokens);
        if (!tokens) {
            printf("Warning: Excerpt %d of '%s' is empty or has tokens not in the vocabulary, skipping it.\n", e, filePath);
            skipped++;
            continue;
        }
        g_excerpts.tokens[g_excerpts.count] = tokens;
        g_excerpts.lengths[g_excerpts.count] = numTokens;
        g_excerpts.itemIndices[g_excerpts.count] = e;
        g_excerpts.count++;
    }
    cJSON_Delete(root);
    recordFileLoad(start);

    printf("Books: loaded %d excerpts from %s/victorian_stories_%04d.json (\"%s\", pass %d",
           g_excerpts.count, g_books[bookIndex].folder, fileIndex, g_books[bookIndex].name, pass);
    if (skipped > 0) {
        printf(", %d skipped", skipped);
    }
    printf(", took %.0f ms)\n", (wallClockSeconds() - start) * 1000.0);
    return g_excerpts.count;
}

static int nextBookWritingSequence(MaterialSequence* out) {
    if (g_excerptCursor.fileIndex < 0) {
        return 0;
    }
    if (g_nextExcerpt >= g_excerpts.count && !advanceToNextBookFile(&g_excerptCursor, loadBookFile)) {
        printf("Warning: No usable book excerpts found; book writing (A) slots stay empty from now on.\n");
        freeTokenListSet(&g_excerpts);
        g_excerptCursor.fileIndex = -1;
        return 0;
    }

    const BookInfo* book = &g_books[g_excerptCursor.bookIndex];
    int instructCount = book->numInstructTokens;
    int excerptLength = g_excerpts.lengths[g_nextExcerpt];
    if (excerptLength > TOKENS_PER_STORY - instructCount) {
        excerptLength = TOKENS_PER_STORY - instructCount;
    }
    int* buffer = g_bookSequences[0];
    memcpy(buffer, book->instructTokens, (size_t)instructCount * sizeof(int));
    memcpy(buffer + instructCount, g_excerpts.tokens[g_nextExcerpt], (size_t)excerptLength * sizeof(int));

    out->task = MATERIAL_BOOK_WRITING;
    out->tokens = buffer;
    out->numTokens = instructCount + excerptLength;
    out->leftStartIndex = instructCount - 1;
    out->rightEndIndex = out->numTokens - 2;
    snprintf(out->label, sizeof(out->label), "Book A (writing): %s file %d excerpt %d (pass %d)",
             book->folder, g_excerptCursor.fileIndex, g_excerpts.itemIndices[g_nextExcerpt], g_excerptCursor.pass);

    g_nextExcerpt++;
    return 1;
}

// ---------------- B / C: book excerpt / summary pairs ----------------

static BookFileCursor g_bookPairCursor = {0, 0, 1, "Book summaries"};
static PairSet g_bookPairs = {};

// The current group of pairs: [g_groupStart, g_groupStart + g_groupSize) of the loaded files,
// with pair g_groupStart + g_groupReverseOffset as its reverse summary (C) pair.
static int g_groupStart = 0;
static int g_groupSize = 0;
static int g_groupReverseOffset = 0;
static bool g_groupSummariesTaken = true;
static bool g_groupReverseTaken = true;
static unsigned long long g_bookRandomState = BOOK_SUMMARY_RANDOM_SEED;

static int loadBookPairFiles(int bookIndex, int fileIndex, int pass) {
    char excerptsPath[512];
    char summariesPath[512];
    snprintf(excerptsPath, sizeof(excerptsPath), "%s/%s/%s/victorian_stories_%04d.json",
             BOOK_SUMMARIES_PATH, BOOK_SUMMARY_EXCERPTS_DIR, g_books[bookIndex].folder, fileIndex);
    snprintf(summariesPath, sizeof(summariesPath), "%s/%s/%s/victorian_stories_%04d.json",
             BOOK_SUMMARIES_PATH, BOOK_SUMMARY_SUMMARIES_DIR, g_books[bookIndex].folder, fileIndex);

    double start = wallClockSeconds();
    int skipped = 0;
    int loaded = loadPairSet(&g_bookPairs, excerptsPath, summariesPath, true, &skipped);
    if (loaded < 0) {
        return -1;
    }
    recordFileLoad(start);
    printf("Book summaries: loaded %d excerpt/summary pairs from %s/victorian_stories_%04d.json (\"%s\", pass %d",
           loaded, g_books[bookIndex].folder, fileIndex, g_books[bookIndex].name, pass);
    if (skipped > 0) {
        printf(", %d skipped", skipped);
    }
    printf(", took %.0f ms)\n", (wallClockSeconds() - start) * 1000.0);
    return loaded;
}

// Starts the next group of up to BOOK_SUMMARY_GROUP_SIZE pairs, loading the next files once
// the loaded ones are used up, and picks the group's reverse summary (C) pair.
static bool startNextBookPairGroup(void) {
    if (g_bookPairCursor.fileIndex < 0) {
        return false;
    }
    int nextStart = g_groupStart + g_groupSize;
    if (nextStart >= g_bookPairs.count) {
        if (!advanceToNextBookFile(&g_bookPairCursor, loadBookPairFiles)) {
            printf("Warning: No usable book excerpt/summary pairs found; book summary (B/C) slots stay empty from now on.\n");
            freePairSet(&g_bookPairs);
            g_bookPairCursor.fileIndex = -1;
            return false;
        }
        nextStart = 0;
    }
    g_groupStart = nextStart;
    g_groupSize = (g_bookPairs.count - nextStart < BOOK_SUMMARY_GROUP_SIZE) ? (g_bookPairs.count - nextStart) : BOOK_SUMMARY_GROUP_SIZE;
    g_groupReverseOffset = (int)(nextRandom(&g_bookRandomState) % (unsigned long long)g_groupSize);
    g_groupSummariesTaken = false;
    g_groupReverseTaken = false;
    return true;
}

static void labelBookPairSequence(MaterialSequence* seq, int pair, bool reverse) {
    snprintf(seq->label, sizeof(seq->label), "Book %s: %s file %d excerpt %d (pass %d)",
             reverse ? "C (reverse summary)" : "B (summary)", g_books[g_bookPairCursor.bookIndex].folder,
             g_bookPairCursor.fileIndex, g_bookPairs.itemIndices[pair], g_bookPairCursor.pass);
}

static int nextBookSummarySequences(MaterialSequence out[MAX_BOOK_SEQUENCES_PER_BATCH]) {
    if (g_groupSummariesTaken && !startNextBookPairGroup()) {
        return 0;
    }
    int count = 0;
    for (int offset = 0; offset < g_groupSize; offset++) {
        if (offset != g_groupReverseOffset) {
            int pair = g_groupStart + offset;
            buildSummaryTaskSequence(&g_bookPairs, pair, false, MATERIAL_BOOK_SUMMARY, g_bookSequences[count], &out[count]);
            labelBookPairSequence(&out[count], pair, false);
            count++;
        }
    }
    g_groupSummariesTaken = true;
    return count;
}

static int nextBookReverseSummarySequence(MaterialSequence* out) {
    if (g_groupReverseTaken && !startNextBookPairGroup()) {
        return 0;
    }
    int pair = g_groupStart + g_groupReverseOffset;
    buildSummaryTaskSequence(&g_bookPairs, pair, true, MATERIAL_BOOK_REVERSE_SUMMARY, g_bookSequences[0], out);
    labelBookPairSequence(out, pair, true);
    g_groupReverseTaken = true;
    return 1;
}

int materialsNextBookSequences(BookTask task, MaterialSequence out[MAX_BOOK_SEQUENCES_PER_BATCH]) {
    if (g_numBooks == 0) {
        return 0;
    }
    switch (task) {
        case BOOK_TASK_WRITING:         return nextBookWritingSequence(&out[0]);
        case BOOK_TASK_EXCERPT_SUMMARY: return nextBookSummarySequences(out);
        case BOOK_TASK_REVERSE_SUMMARY: return nextBookReverseSummarySequence(&out[0]);
        default:                        return 0;
    }
}

static void booksInit(void) {
    cJSON* root = readJsonFile(BOOK_MANIFEST_PATH, false);
    if (!root) {
        printf("Warning: Book manifest not found at '%s'; book slots stay empty.\n", BOOK_MANIFEST_PATH);
        return;
    }

    int numEntries = cJSON_GetArraySize(root);
    g_books = (BookInfo*)calloc((size_t)(numEntries > 0 ? numEntries : 1), sizeof(BookInfo));
    g_numBooks = 0;

    for (cJSON* entry = root->child; entry != nullptr; entry = entry->next) {
        cJSON* nameItem = cJSON_GetObjectItemCaseSensitive(entry, "name");
        cJSON* tokensItem = cJSON_GetObjectItemCaseSensitive(entry, "tokens");
        int numTitleTokens = (tokensItem && cJSON_IsArray(tokensItem)) ? cJSON_GetArraySize(tokensItem) : 0;
        if (!entry->string || numTitleTokens <= 0) {
            printf("Warning: Book manifest entry '%s' has no title tokens, skipping.\n",
                   entry->string ? entry->string : "?");
            continue;
        }

        char** titleTokens = (char**)calloc((size_t)numTitleTokens, sizeof(char*));
        for (int t = 0; t < numTitleTokens; t++) {
            cJSON* tokItem = cJSON_GetArrayItem(tokensItem, t);
            titleTokens[t] = (char*)((tokItem && cJSON_IsString(tokItem)) ? tokItem->valuestring : "");
        }
        BookInfo* book = &g_books[g_numBooks];
        book->numInstructTokens = instructBuildBookTokens(titleTokens, numTitleTokens,
                                                          book->instructTokens, BOOK_MAX_INSTRUCT_TOKENS);
        free(titleTokens);
        if (book->numInstructTokens <= 0) {
            printf("Warning: Could not build the instruct prefix for book '%s', skipping.\n", entry->string);
            continue;
        }

        book->folder = strdup(entry->string);
        book->name = strdup((nameItem && cJSON_IsString(nameItem)) ? nameItem->valuestring : entry->string);
        g_numBooks++;
    }
    cJSON_Delete(root);

    printf("Books: %d books in '%s' (trained in this order):\n", g_numBooks, BOOK_MANIFEST_PATH);
    for (int b = 0; b < g_numBooks; b++) {
        printf("  %2d. %s (\"%s\", %d instruct tokens)\n",
               b + 1, g_books[b].folder, g_books[b].name, g_books[b].numInstructTokens);
    }
    printf("Book summaries (B/C): excerpt/summary pairs from %s/{%s,%s}, reverse-summary pick seed %llu\n",
           BOOK_SUMMARIES_PATH, BOOK_SUMMARY_EXCERPTS_DIR, BOOK_SUMMARY_SUMMARIES_DIR, BOOK_SUMMARY_RANDOM_SEED);
}

// ============================================================================
// INIT / CLEANUP
// ============================================================================

void materialsInit(const char* storiesPath) {
    materialsCleanup();
    g_storiesPath = strdup(storiesPath);
    storySummariesInit();
    booksInit();
}

void materialsCleanup(void) {
    freePairSet(&g_storyPairs);
    for (int e = 0; e < g_numStorySummaryEntries; e++) {
        free(g_storySummaryEntries[e].summaryFile);
        free(g_storySummaryEntries[e].storyFile);
    }
    free(g_storySummaryEntries);
    free(g_storiesPath);
    g_storySummaryEntries = nullptr;
    g_numStorySummaryEntries = 0;
    g_storiesPath = nullptr;
    g_storySummaryEntry = -1;
    g_storySummaryPass = 1;
    g_storySummariesAvailable = false;
    g_storyNextGroupStart = 0;

    freeTokenListSet(&g_excerpts);
    freePairSet(&g_bookPairs);
    for (int b = 0; b < g_numBooks; b++) {
        free(g_books[b].folder);
        free(g_books[b].name);
    }
    free(g_books);
    g_books = nullptr;
    g_numBooks = 0;
    g_nextExcerpt = 0;
    g_excerptCursor.bookIndex = 0;
    g_excerptCursor.fileIndex = 0;
    g_excerptCursor.pass = 1;
    g_bookPairCursor.bookIndex = 0;
    g_bookPairCursor.fileIndex = 0;
    g_bookPairCursor.pass = 1;
    g_groupStart = 0;
    g_groupSize = 0;
    g_groupSummariesTaken = true;
    g_groupReverseTaken = true;
    g_bookRandomState = BOOK_SUMMARY_RANDOM_SEED;
}
