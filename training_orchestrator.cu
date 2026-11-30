/*
 * training_orchestrator.cu
 * Module for orchestrating the training loop over tokenized stories
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>
#include <sys/stat.h>
#include <dirent.h>
#include <unistd.h>
#include <time.h>

#include "cJSON/cJSON.h"
#include "network_meta.h"
#include "network_globals.h"
#include "load_model.h"
#include "inference.h"
#include "training.h"
#include "training_orchestrator.h"
#include "training_orchestrator_instruct_helper.h"
#include "training_orchestrator_materials_helper.h"
#include "optimizer.h"
#include "save_model.h"

// ============================================================================
// CONFIGURATION CONSTANTS
// ============================================================================

// Base path for tokenized stories
#define TOKENIZED_STORIES_PATH "../tokenizedStories2"

// Printing frequency: print every N batches (set to 1 to print all).
// Mixed batches print batches N, 2N, 3N, ...: with N a multiple of 3 every printed batch is
// a book batch, and with N not a multiple of 9 the printed book task cycles A, B, C
// (48: batch 48 is A, 96 B, 144 C, 192 A, ...).
#define PRINT_EVERY_N_BATCHES 48

// Save frequency: save model every N optimizer iterations (100k = 100000)
#define SAVE_EVERY_N_ITERATIONS 10000

// Model save path template (iteration number will be inserted)
#define MODEL_SAVE_PATH "./model/victorian_weights_iter_%d.bin"

// Whether to prepend per-story instruct data before training on each story.
// Set to 0 to disable instruct entirely and train on raw stories only.
#define USE_INSTRUCT_DATA 1

// ============================================================================
// MODULE-LEVEL STORAGE
// ============================================================================

// Host-side storage for rightEndIndices (kept on host for easy access in inner loop)
static int* hostRightEndIndices_storage = nullptr;
static int hostRightEndIndices_count = 0;

// Host-side copy of the loaded stories' token indices (kept on host so the batch's
// unique token set can be built for CONFIG_PLE embedding updates). Layout mirrors
// trainingStoryTokens_DEVICE: [story * TOKENS_PER_STORY + position].
static int* hostStoryTokens_storage = nullptr;

// Host-side storage for leftStartIndices (first token position that contributes
// gradients). With instruct prepended this is the last instruct token (the second
// \n), so the instruct tokens themselves are not trained as prediction targets.
static int* hostLeftStartIndices_storage = nullptr;

// Probability the model gave each position's actual next token (for the loss and the
// prediction preview), on the device and on the host; maxL floats each, allocated on first use.
static float* targetProbabilities_DEVICE = nullptr;
static float* hostTargetProbabilities = nullptr;

// Runtime flag: instruct prepending is active (config enabled AND metadata loaded).
static bool instructActive = false;

DataLoadTiming dataLoadTiming = {0, 0.0, 0.0, 0, 0.0};

double wallClockSeconds(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

// For positions 0..L-1, picks the softmax probability of the actual next token
// (vocabScores_postSoftmax is column-major [vocabSize, L]), so computing a sequence's loss
// copies L floats to the host instead of the whole [vocabSize, L] softmax.
__global__ void gatherTargetProbabilities(float* targetProbabilities, const float* vocabScores_postSoftmax,
                                          const int* seqTokenIndices, int L) {
    int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= L) {
        return;
    }
    targetProbabilities[pos] = vocabScores_postSoftmax[(size_t)pos * vocabSize + seqTokenIndices[pos + 1]];
}

// ============================================================================
// HELPER FUNCTIONS
// ============================================================================

// Check if a file exists
static bool fileExists(const char* path) {
    struct stat buffer;
    return (stat(path, &buffer) == 0);
}

// Generate the path for a tokenized stories file given its index (1-based)
// Example: index 1 -> "../tokenizedStories2/victorian_stories_0001.json"
static void getStoriesFilePath(int fileIndex, char* outPath, size_t outSize) {
    snprintf(outPath, outSize, "%s/victorian_stories_%04d.json", TOKENIZED_STORIES_PATH, fileIndex);
}

// Wait for user to press Enter
static void waitForKeypress() {
    printf("\nPress Enter to continue...\n");
    // Clear any pending input
    int c;
    while ((c = getchar()) != '\n' && c != EOF) {}
    getchar();  // Wait for Enter
}

// Get display-safe token string
static void getDisplayToken(int tokenIdx, char* outStr, size_t outSize) {
    const char* tokenStr = vocabGetToken(tokenIdx);
    if (tokenStr) {
        if (strcmp(tokenStr, "\n") == 0) {
            snprintf(outStr, outSize, "[\\n]");
        } else if (strcmp(tokenStr, "\t") == 0) {
            snprintf(outStr, outSize, "[\\t]");
        } else if (strcmp(tokenStr, " ") == 0) {
            snprintf(outStr, outSize, "[SP]");
        } else if (strlen(tokenStr) == 0) {
            snprintf(outStr, outSize, "[EMPTY]");
        } else {
            snprintf(outStr, outSize, "%s", tokenStr);
        }
    } else {
        snprintf(outStr, outSize, "[idx=%d]", tokenIdx);
    }
}

// ============================================================================
// STORY LOADING FUNCTIONS
// ============================================================================

// Load all stories from a single JSON file into device memory
// Returns: number of stories loaded, or -1 on error
static int loadStoriesFromFile(const char* filePath, int fileIndex, int* numStoriesOut) {
    printf("--- Loading stories from %s ---\n", filePath);
    
    // Open and read file
    FILE* file = fopen(filePath, "rb");
    if (!file) {
        printf("Error: Stories file not found at '%s'\n", filePath);
        return -1;
    }
    
    // Get file size
    fseek(file, 0, SEEK_END);
    size_t fileSize = ftell(file);
    fseek(file, 0, SEEK_SET);
    
    // Read file content
    char* jsonContent = (char*)malloc(fileSize + 1);
    if (!jsonContent) {
        printf("Error: Failed to allocate memory for stories file.\n");
        fclose(file);
        return -1;
    }
    
    fread(jsonContent, 1, fileSize, file);
    jsonContent[fileSize] = '\0';
    fclose(file);
    
    // Parse JSON
    cJSON* root = cJSON_Parse(jsonContent);
    if (!root) {
        printf("Error: Failed to parse stories JSON.\n");
        free(jsonContent);
        return -1;
    }
    
    if (!cJSON_IsArray(root)) {
        printf("Error: Stories JSON is not an array.\n");
        cJSON_Delete(root);
        free(jsonContent);
        return -1;
    }
    
    int numStories = cJSON_GetArraySize(root);
    if (numStories == 0) {
        printf("Warning: Stories file is empty.\n");
        cJSON_Delete(root);
        free(jsonContent);
        *numStoriesOut = 0;
        return 0;
    }
    
    if (numStories > MAX_TRAINING_STORIES) {
        printf("Warning: File contains %d stories, truncating to %d.\n", numStories, MAX_TRAINING_STORIES);
        numStories = MAX_TRAINING_STORIES;
    }
    
    printf("Processing %d stories...\n", numStories);
    
    // Optionally load the matching instruct file for this story file. Each story
    // in the file is paired with the instruct entry at the same index.
    cJSON* instructRoot = nullptr;
    if (instructActive) {
        instructRoot = instructLoadFile(fileIndex);
        if (!instructRoot) {
            printf("Warning: No instruct data for file %d; training on raw stories.\n", fileIndex);
        }
    }
    
    // Allocate host buffer for all stories' token indices and rightEndIndices
    // Format: [story0_token0, story0_token1, ..., story0_tokenN, story1_token0, ...]
    int* hostTokenIndices = (int*)malloc(numStories * TOKENS_PER_STORY * sizeof(int));
    int* hostRightEndIndices = (int*)malloc(numStories * sizeof(int));
    int* hostLeftStartIndices = (int*)malloc(numStories * sizeof(int));
    
    if (!hostTokenIndices || !hostRightEndIndices || !hostLeftStartIndices) {
        printf("Error: Failed to allocate host memory for token indices.\n");
        if (hostTokenIndices) free(hostTokenIndices);
        if (hostRightEndIndices) free(hostRightEndIndices);
        if (hostLeftStartIndices) free(hostLeftStartIndices);
        if (instructRoot) cJSON_Delete(instructRoot);
        cJSON_Delete(root);
        free(jsonContent);
        return -1;
    }
    
    // Process each story
    int storiesLoaded = 0;
    for (int storyIdx = 0; storyIdx < numStories; storyIdx++) {
        cJSON* storyArr = cJSON_GetArrayItem(root, storyIdx);
        if (!storyArr || !cJSON_IsArray(storyArr)) {
            printf("Warning: Story at index %d is not an array, skipping.\n", storyIdx);
            continue;
        }
        
        int storyTokenCount = cJSON_GetArraySize(storyArr);
        if (storyTokenCount == 0) {
            printf("Warning: Story at index %d has no tokens, skipping.\n", storyIdx);
            continue;
        }
        
        // Build the instruct token prefix for this story (if enabled/available).
        // These indices are prepended before the story's own tokens so the whole
        // sequence is trained as one unit.
        int instructTokens[TOKENS_PER_STORY];
        int instructCount = 0;
        if (instructRoot) {
            int built = instructBuildTokens(instructRoot, storyIdx, instructTokens, TOKENS_PER_STORY);
            if (built > 0) {
                instructCount = built;
            }
        }
        
        // Remaining capacity for the story's own tokens after the instruct prefix.
        int storyCapacity = TOKENS_PER_STORY - instructCount;
        if (storyCapacity < 2) {
            // Instruct prefix left no room for a meaningful story; drop the prefix.
            instructCount = 0;
            storyCapacity = TOKENS_PER_STORY;
        }
        
        // Calculate rightEndIndex: the last position from which a prediction can be made.
        // The combined sequence is [instruct tokens][story tokens], capped at
        // TOKENS_PER_STORY (maxL+1). The token at rightEndIndex+1 is the target for
        // the prediction at rightEndIndex.
        // Example: 30-token story → load 30, rightEndIndex = 28, L = 29
        // Example: 1000-token story (maxL=256) → load 257, rightEndIndex = 255, L = 256
        int storyTokensToLoad = (storyTokenCount > storyCapacity)
                          ? storyCapacity
                          : storyTokenCount;
        int tokensToLoad = instructCount + storyTokensToLoad;
        int rightEndIndex = tokensToLoad - 2;
        if (rightEndIndex < 0) {
            printf("Warning: Story at index %d has fewer than 2 tokens, skipping.\n", storyIdx);
            continue;  // Need at least 2 tokens for one prediction
        }
        
        hostRightEndIndices[storiesLoaded] = rightEndIndex;
        
        // Gradients start at the last instruct token (the second \n) so the instruct
        // prefix is used as context but not trained as prediction targets. Without
        // instruct, gradients start at position 0.
        hostLeftStartIndices[storiesLoaded] = (instructCount > 0) ? (instructCount - 1) : 0;
        
        // Calculate base offset for this story in the token array
        int baseOffset = storiesLoaded * TOKENS_PER_STORY;
        
        // Copy the instruct prefix tokens first.
        for (int i = 0; i < instructCount; i++) {
            hostTokenIndices[baseOffset + i] = instructTokens[i];
        }
        
        // Process story tokens (up to storyTokensToLoad tokens), placed after the prefix.
        int tokensToProcess = storyTokensToLoad;
        
        bool tokenError = false;
        for (int tokenPos = 0; tokenPos < tokensToProcess && !tokenError; tokenPos++) {
            cJSON* tokenItem = cJSON_GetArrayItem(storyArr, tokenPos);
            if (!tokenItem || !cJSON_IsString(tokenItem)) {
                printf("Warning: Token at position %d in story %d is not a string.\n", tokenPos, storyIdx);
                tokenError = true;
                break;
            }
            
            const char* tokenStr = tokenItem->valuestring;
            int tokenIndex = vocabLookup(tokenStr);
            if (tokenIndex < 0) {
                printf("Warning: Token '%s' not found in vocabulary (story %d, pos %d).\n", 
                       tokenStr, storyIdx, tokenPos);
                tokenError = true;
                break;
            }
            
            hostTokenIndices[baseOffset + instructCount + tokenPos] = tokenIndex;
        }
        
        if (tokenError) {
            continue;  // Skip this story
        }
        
        // Pad remaining positions with padding token (~)
        for (int tokenPos = instructCount + tokensToProcess; tokenPos < TOKENS_PER_STORY; tokenPos++) {
            hostTokenIndices[baseOffset + tokenPos] = PADDING_TOKEN_INDEX;
        }
        
        storiesLoaded++;
    }
    
    printf("Successfully processed %d stories (out of %d in file).\n", storiesLoaded, numStories);
    
    // Copy to device memory
    if (storiesLoaded > 0) {
        // Syncing first keeps any wait for the GPU's earlier work out of the measured copy time.
        cudaDeviceSynchronize();
        double copyStart = wallClockSeconds();
        cudaMemcpy(trainingStoryTokens_DEVICE, hostTokenIndices, 
                   storiesLoaded * TOKENS_PER_STORY * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(trainingStoryRightEndIndices_DEVICE, hostRightEndIndices,
                   storiesLoaded * sizeof(int), cudaMemcpyHostToDevice);
        dataLoadTiming.storyFileGpuCopySeconds += wallClockSeconds() - copyStart;
        printf("Copied %d stories to GPU memory (slot size = %d tokens).\n", 
               storiesLoaded, TOKENS_PER_STORY);
    }
    
    // Keep the host token indices around (needed to build the batch's unique token
    // set for CONFIG_PLE embedding updates). Free any previous allocation first.
    if (hostStoryTokens_storage != nullptr) {
        free(hostStoryTokens_storage);
    }
    hostStoryTokens_storage = hostTokenIndices;
    
    // Keep rightEndIndices on host for easy access in inner loop
    // Free any previous allocation
    if (hostRightEndIndices_storage != nullptr) {
        free(hostRightEndIndices_storage);
    }
    hostRightEndIndices_storage = hostRightEndIndices;
    hostRightEndIndices_count = storiesLoaded;
    
    if (hostLeftStartIndices_storage != nullptr) {
        free(hostLeftStartIndices_storage);
    }
    hostLeftStartIndices_storage = hostLeftStartIndices;
    
    if (instructRoot) cJSON_Delete(instructRoot);
    cJSON_Delete(root);
    free(jsonContent);
    
    *numStoriesOut = storiesLoaded;
    return 0;
}

// ============================================================================
// SEQUENCE PROCESSING AND LOGGING
// ============================================================================

// Return type for processSequence: total loss and prediction count
typedef struct {
    float totalLoss;
    int numPredictions;
} SequenceLossResult;

// Process a single sequence: run inference, compute loss, compute gradients
// hostTokens:     the sequence's L+1 token indices on the host
// deviceTokens:   the same tokens on the device, or nullptr to upload them from hostTokens
// leftStartIndex: first position that contributes gradients (last instruct token, or 0)
// rightEndIndex:  last position that predicts a token
// label / bodyLabel: names used in the prediction preview (e.g. "Story 12" / "story")
// computeLoss: if true, compute (and return) the sequence loss
// printTokens: if true, print a token-by-token prediction preview
//              (only the first 20 and last 20 positions). Requires computeLoss.
// Returns: total loss and number of predictions for this sequence
static SequenceLossResult processTokenSequence(const int* hostTokens, const int* deviceTokens,
                                               int leftStartIndex, int rightEndIndex,
                                               const char* label, const char* bodyLabel,
                                               bool computeLoss, bool printTokens) {
    int L = rightEndIndex + 1;  // Number of positions for inference (0..rightEndIndex)
    
    // Copy the sequence's L+1 tokens to seqTokenIndices_DEVICE
    // Inference processes L positions (0..L-1 = 0..rightEndIndex)
    // Token at index L (= rightEndIndex+1) is the target for position rightEndIndex
    if (deviceTokens != nullptr) {
        cudaMemcpy(seqTokenIndices_DEVICE, deviceTokens, (L + 1) * sizeof(int), cudaMemcpyDeviceToDevice);
    } else {
        // A copy from (pageable) host memory waits for the GPU's earlier work anyway; syncing
        // first keeps that wait out of the measured upload time.
        cudaDeviceSynchronize();
        double uploadStart = wallClockSeconds();
        cudaMemcpy(seqTokenIndices_DEVICE, hostTokens, (L + 1) * sizeof(int), cudaMemcpyHostToDevice);
        dataLoadTiming.sequencesUploaded++;
        dataLoadTiming.sequenceUploadSeconds += wallClockSeconds() - uploadStart;
    }
    
    // Run forward pass (inference) over L positions
    runInference(L);
    
    float totalLoss = 0.0f;
    int numPredictions = 0;
    
    // Compute loss only when requested
    if (computeLoss) {
        // Token indices on the host (needed for target lookup)
        memcpy(seqTokenIndices, hostTokens, (L + 1) * sizeof(int));
        
        if (targetProbabilities_DEVICE == nullptr) {
            cudaMalloc((void**)&targetProbabilities_DEVICE, maxL * sizeof(float));
            hostTargetProbabilities = (float*)malloc(maxL * sizeof(float));
        }
        int numBlocks = (L + threadsPerBlock - 1) / threadsPerBlock;
        gatherTargetProbabilities<<<numBlocks, threadsPerBlock>>>(targetProbabilities_DEVICE, vocabScores_postSoftmax_DEVICE,
                                                                 seqTokenIndices_DEVICE, L);
        cudaMemcpy(hostTargetProbabilities, targetProbabilities_DEVICE, L * sizeof(float), cudaMemcpyDeviceToHost);
        
        // Loss and preview cover only the trained region [leftStartIndex, rightEndIndex].
        // Only the first 20 and last 20 positions of that region are printed as a preview.
        int previewHeadEnd = leftStartIndex + 20;      // print positions [leftStartIndex, leftStartIndex+20)
        int previewTailStart = rightEndIndex - 19;     // print positions [rightEndIndex-19, rightEndIndex]
        if (printTokens) {
            printf("\n--- %s prediction preview (first & last 20 of %d positions) ---\n",
                   label, rightEndIndex - leftStartIndex + 1);
            
            // Log the instruct prefix (positions 0..leftStartIndex-1) before the story
            // tokens. These positions are context only (not trained), shown here in full,
            // except for long prompts (the book summary tasks), shortened to their first
            // and last 20 positions.
            if (leftStartIndex > 0) {
                printf("[instruct prefix, %d tokens]\n", leftStartIndex);
                bool shortenPrefix = leftStartIndex > 100;
                for (int pos = 0; pos < leftStartIndex; pos++) {
                    if (shortenPrefix && pos >= 20 && pos < leftStartIndex - 20) {
                        if (pos == 20) {
                            printf("   ... (%d prompt positions omitted) ...\n", leftStartIndex - 40);
                        }
                        continue;
                    }
                    int curIdx = seqTokenIndices[pos];
                    int nextIdx = seqTokenIndices[pos + 1];
                    float p = hostTargetProbabilities[pos];
                    if (p < 0.0001f) p = 0.0001f;
                    char curStr[64];
                    char nextStr[64];
                    getDisplayToken(curIdx, curStr, sizeof(curStr));
                    getDisplayToken(nextIdx, nextStr, sizeof(nextStr));
                    printf("%s --> %s (%.2f%%)\n", curStr, nextStr, p * 100.0f);
                }
                printf("[%s]\n", bodyLabel);
            }
        }
        
        // For each position from leftStartIndex to rightEndIndex, we predict the next token
        for (int pos = leftStartIndex; pos <= rightEndIndex; pos++) {
            int currentTokenIdx = seqTokenIndices[pos];
            int nextTokenIdx = seqTokenIndices[pos + 1];  // Target token
            
            // Skip padding predictions
            /*if (nextTokenIdx == PADDING_TOKEN_INDEX) {
                continue;
            }*/
            
            // Get softmax probability for the correct next token
            // vocabScores_postSoftmax is column-major: column 'pos' starts at pos * vocabSize
            float correctProb = hostTargetProbabilities[pos];
            if (correctProb < 0.0001f) {
                correctProb = 0.0001f;
            }
            // Accumulate loss: -log(probability)
            totalLoss += -logf(correctProb);
            numPredictions++;
            
            if (printTokens) {
                if (pos < previewHeadEnd || pos >= previewTailStart) {
                    char currentTokenStr[64];
                    char nextTokenStr[64];
                    getDisplayToken(currentTokenIdx, currentTokenStr, sizeof(currentTokenStr));
                    getDisplayToken(nextTokenIdx, nextTokenStr, sizeof(nextTokenStr));
                    printf("%s --> %s (%.2f%%)\n", currentTokenStr, nextTokenStr, correctProb * 100.0f);
                } else if (pos == previewHeadEnd) {
                    printf("   ... (%d positions omitted) ...\n", previewTailStart - previewHeadEnd);
                }
            }
        }
    }
    
    // ========================================================================
    // Compute gradients for backpropagation
    // ========================================================================
    getGradientsForTraining(leftStartIndex, rightEndIndex, L);
    
    SequenceLossResult result;
    result.totalLoss = totalLoss;
    result.numPredictions = numPredictions;
    return result;
}

// Process story `storyIndex` (0-based) of the currently loaded story file.
// The instruct prefix (if any) is context only: gradients start at its last token.
static SequenceLossResult processStorySequence(int storyIndex, const char* label, bool computeLoss, bool printTokens) {
    int storyOffset = storyIndex * TOKENS_PER_STORY;
    return processTokenSequence(hostStoryTokens_storage + storyOffset,
                                trainingStoryTokens_DEVICE + storyOffset,
                                hostLeftStartIndices_storage[storyIndex],
                                hostRightEndIndices_storage[storyIndex],
                                label, "story", computeLoss, printTokens);
}

static SequenceLossResult processSequence(int storyIndex, bool computeLoss, bool printTokens) {
    char label[64];
    snprintf(label, sizeof(label), "Story %d", storyIndex);
    return processStorySequence(storyIndex, label, computeLoss, printTokens);
}

// ============================================================================
// SHARED BATCH HELPERS
// ============================================================================

// CONFIG_PLE: unique token indices touched across a whole batch. Each sequence's tokens
// (positions 0..rightEndIndex, matching grad_ple_embeddings) are added right after it is
// processed, and the set is uploaded once before the optimizer step so the optimizer only
// updates (and re-zeroes) the PLE embedding rows that actually received gradient.
static char* pleTokenSeen = nullptr;
static int pleUniqueTokenCount = 0;

static void addSequenceToBatchUniqueTokens(const int* hostTokens, int rightEndIndex) {
    if (pleTokenSeen == nullptr) {
        pleTokenSeen = (char*)calloc(vocabSize, sizeof(char));
    }
    for (int pos = 0; pos <= rightEndIndex; pos++) {
        int tok = hostTokens[pos];
        if (tok >= 0 && tok < vocabSize && !pleTokenSeen[tok]) {
            pleTokenSeen[tok] = 1;
            unique_seqTokenIndices_batch[pleUniqueTokenCount++] = tok;
        }
    }
}

// Uploads the batch's unique tokens, resets the set for the next batch and returns the count.
static int uploadBatchUniqueTokens(void) {
    int uniqueCount = pleUniqueTokenCount;
    // Reset only the flags we set (cheaper than clearing the whole vocab).
    for (int i = 0; i < uniqueCount; i++) {
        pleTokenSeen[unique_seqTokenIndices_batch[i]] = 0;
    }
    cudaMemcpy(unique_seqTokenIndices_batch_DEVICE, unique_seqTokenIndices_batch,
               uniqueCount * sizeof(int), cudaMemcpyHostToDevice);
    pleUniqueTokenCount = 0;
    return uniqueCount;
}

// Final save if training produced work and the last iteration wasn't already a save point
static void saveFinalModelWeights(int globalIterationCount) {
    if (globalIterationCount > 0 && globalIterationCount % SAVE_EVERY_N_ITERATIONS != 0) {
        char saveFilePath[256];
        snprintf(saveFilePath, sizeof(saveFilePath), MODEL_SAVE_PATH, globalIterationCount);
        printf("Saving final model weights at iteration %d...\n", globalIterationCount);
        saveModelWeights(saveFilePath, globalIterationCount);
    }
}

static void releaseTrainingHostStorage(void) {
    if (hostTargetProbabilities != nullptr) {
        free(hostTargetProbabilities);
        cudaFree(targetProbabilities_DEVICE);
        hostTargetProbabilities = nullptr;
        targetProbabilities_DEVICE = nullptr;
    }
    if (hostRightEndIndices_storage != nullptr) {
        free(hostRightEndIndices_storage);
        hostRightEndIndices_storage = nullptr;
        hostRightEndIndices_count = 0;
    }
    if (hostLeftStartIndices_storage != nullptr) {
        free(hostLeftStartIndices_storage);
        hostLeftStartIndices_storage = nullptr;
    }
    if (hostStoryTokens_storage != nullptr) {
        free(hostStoryTokens_storage);
        hostStoryTokens_storage = nullptr;
    }
    
    if (instructActive) {
        instructCleanup();
        instructActive = false;
    }
}

// ============================================================================
// MAIN TRAINING LOOP
// ============================================================================

// Learning rate warmup configuration
#define LR_START 1e-5f        // Starting learning rate
#define LR_END 5e-5f          // Final learning rate after warmup
#define LR_WARMUP_STEPS 10000 // Number of iterations for warmup

// Calculate learning rate with linear warmup
static float getLearningRate(int iteration) {
    if (iteration >= LR_WARMUP_STEPS) {
        return LR_END;
    }
    // Linear interpolation from LR_START to LR_END
    float progress = (float)iteration / (float)LR_WARMUP_STEPS;
    return LR_START + progress * (LR_END - LR_START);
}

// ============================================================================
// MIXED BATCH TRAINING LOOP (CONFIG_MIXED_BATCHES)
// ============================================================================

// Batch layout. The gradients are always averaged over TRAINING_BATCH_SIZE (8), whatever the
// number of sequences actually trained:
//   no-books batch: 6 stories + 4 story summaries + 1 story reverse summary
//   books A batch:  5 stories + 4 story summaries + 1 story reverse summary + 1 book excerpt
//   books B batch:  5 stories + 4 story summaries + 1 story reverse summary + 4 book excerpt summaries
//   books C batch:  5 stories + 4 story summaries + 1 story reverse summary + 1 book reverse summary
#define MIXED_BOOK_BATCH_EVERY 3          // every 3rd batch is a book batch
#define MIXED_STORIES_PER_STORY_BATCH 6
#define MIXED_STORIES_PER_BOOK_BATCH 5
#define MIXED_MAX_MATERIAL_SEQUENCES_PER_BATCH (MAX_STORY_SUMMARY_SEQUENCES_PER_BATCH + MAX_BOOK_SEQUENCES_PER_BATCH)
#define MIXED_MAX_SEQUENCES_PER_BATCH (MIXED_STORIES_PER_STORY_BATCH + MIXED_MAX_MATERIAL_SEQUENCES_PER_BATCH)

static const char* bookTaskName(BookTask task) {
    switch (task) {
        case BOOK_TASK_WRITING:         return "books A";
        case BOOK_TASK_EXCERPT_SUMMARY: return "books B";
        case BOOK_TASK_REVERSE_SUMMARY: return "books C";
        default:                        return "no books";
    }
}

// What the trained part of a material sequence is, for the prediction preview.
static const char* materialBodyLabel(MaterialTask task) {
    switch (task) {
        case MATERIAL_STORY_SUMMARY:
        case MATERIAL_BOOK_SUMMARY:          return "summary";
        case MATERIAL_STORY_REVERSE_SUMMARY: return "story";
        case MATERIAL_BOOK_WRITING:          return "book";
        case MATERIAL_BOOK_REVERSE_SUMMARY:  return "excerpt";
        default:                             return "?";
    }
}

// The story files of the story track, read in order as one continuous stream (so a batch
// can span two files).
typedef struct {
    int nextFileIndex;       // next story file to load (1-based)
    int loadedFileIndex;     // story file currently loaded (0 = none yet)
    int numStoriesLoaded;    // stories in the loaded file
    int nextStoryIndex;      // next story within the loaded file
    int totalStoriesLoaded;
    bool exhausted;          // no story files left
} StoryStream;

// Returns the index (within the loaded file) of the next story, loading the next story
// file once the current one is used up; -1 when no story files are left.
static int nextStoryFromStream(StoryStream* stream) {
    while (stream->nextStoryIndex >= stream->numStoriesLoaded) {
        if (stream->exhausted) {
            return -1;
        }
        char filePath[512];
        getStoriesFilePath(stream->nextFileIndex, filePath, sizeof(filePath));
        if (!fileExists(filePath)) {
            printf("No more story files found (checked %s).\n", filePath);
            stream->exhausted = true;
            return -1;
        }

        int fileIndex = stream->nextFileIndex++;
        int numStoriesLoaded = 0;
        cudaDeviceSynchronize();  // keeps the wait for the GPU's queued work out of the load time
        double loadStart = wallClockSeconds();
        if (loadStoriesFromFile(filePath, fileIndex, &numStoriesLoaded) != 0) {
            printf("Error loading stories from %s, skipping to next file.\n", filePath);
            continue;
        }
        double loadSeconds = wallClockSeconds() - loadStart;
        dataLoadTiming.filesLoaded++;
        dataLoadTiming.fileLoadSeconds += loadSeconds;
        if (numStoriesLoaded == 0) {
            printf("No valid stories in %s, skipping to next file.\n", filePath);
            continue;
        }

        stream->loadedFileIndex = fileIndex;
        stream->numStoriesLoaded = numStoriesLoaded;
        stream->nextStoryIndex = 0;
        stream->totalStoriesLoaded += numStoriesLoaded;
        printf("Loaded %d stories from file %d in %.0f ms. Total processed so far: %d\n",
               numStoriesLoaded, fileIndex, loadSeconds * 1000.0, stream->totalStoriesLoaded);

        // Rest period after loading new JSON to let GPU cool down
        printf("Resting for 10 seconds...\n");
        sleep(10);
    }
    return stream->nextStoryIndex++;
}

// Batch n (1-based): n % 3 != 0 -> 6 stories; n % 3 == 0 -> 5 stories + book sequences, the
// book task going A, B, C, A, ... over the book batches (batch 3: A, 6: B, 9: C, 12: A).
// Every batch also trains 4 story summaries + 1 story reverse summary. Within a batch the
// stories come first, then the story summaries, then the book sequences. Every batch counts
// as TRAINING_BATCH_SIZE (8) sequences in the optimizer's gradient average.
static int runMixedBatchTrainingLoop(void) {
    printf("\n========================================\n");
    printf("Starting Training Loop (mixed batches: stories + story summaries + books)\n");
    printf("========================================\n\n");
    
    // Initialize instruct category metadata (used to build per-story prefixes).
    if (USE_INSTRUCT_DATA) {
        instructActive = (instructInit() == 0);
        if (!instructActive) {
            printf("Warning: Failed to initialize instruct metadata; disabling instruct prepend.\n");
        }
    }
    materialsInit(TOKENIZED_STORIES_PATH);
    
    StoryStream stories = {1, 0, 0, 0, 0, false};
    int globalIterationCount = 0;  // Track total optimizer steps
    int previewTurn = 0;           // rotates the preview over the printed batches without books
    double trainingStart = wallClockSeconds();
    
    // Global cumulative story loss (sampled: only from printed batches, as in the
    // stories-only path, so "Batch loss" / "Global loss" stay comparable across runs)
    double globalCumulativeLoss = 0.0;
    long long globalCumulativePredictions = 0;
    
    // Cumulative story writing loss over every story trained, and loss per material task
    // over every material sequence trained (each loss costs only L floats copied to the host)
    double storyCumulativeLoss = 0.0;
    long long storyCumulativePredictions = 0;
    double materialCumulativeLoss[NUM_MATERIAL_TASKS] = {0.0};
    long long materialCumulativePredictions[NUM_MATERIAL_TASKS] = {0};
    int materialSequencesTrained[NUM_MATERIAL_TASKS] = {0};
    
    bool storiesLeft = true;
    while (storiesLeft) {
        int batchNumber = globalIterationCount + 1;
        BookTask bookTask = BOOK_TASK_NONE;
        if (batchNumber % MIXED_BOOK_BATCH_EVERY == 0) {
            bookTask = (BookTask)((batchNumber / MIXED_BOOK_BATCH_EVERY - 1) % NUM_BOOK_TASKS);
        }
        int storySlots = (bookTask == BOOK_TASK_NONE) ? MIXED_STORIES_PER_STORY_BATCH : MIXED_STORIES_PER_BOOK_BATCH;
        
        // The batch's material sequences (trained after its stories): story summaries, then book material
        MaterialSequence materials[MIXED_MAX_MATERIAL_SEQUENCES_PER_BATCH];
        int numStorySummaries = materialsNextStorySummarySequences(materials);
        int numBookMaterials = (bookTask != BOOK_TASK_NONE)
            ? materialsNextBookSequences(bookTask, materials + numStorySummaries) : 0;
        int numMaterials = numStorySummaries + numBookMaterials;
        
        // Determine if we should print this batch (every N batches, on batch numbers N, 2N, ...)
        bool shouldPrintThisBatch = (batchNumber % PRINT_EVERY_N_BATCHES == 0);
        
        // The sequence whose token-by-token preview is printed: the last book sequence in book
        // batches; otherwise, in turn, the last story, the story summary and the story reverse summary.
        int previewSequence = -1;
        if (shouldPrintThisBatch) {
            printf("\n==== Batch %d: %d stories + %d other sequences (%s) [iter %d] ====\n",
                   batchNumber, storySlots, numMaterials, bookTaskName(bookTask), batchNumber);
            previewSequence = storySlots - 1;
            if (numBookMaterials > 0) {
                previewSequence = storySlots + numMaterials - 1;
            } else {
                int turn = previewTurn++ % 3;
                MaterialTask wanted = (turn == 1) ? MATERIAL_STORY_SUMMARY : MATERIAL_STORY_REVERSE_SUMMARY;
                for (int m = 0; m < numStorySummaries && turn > 0; m++) {
                    if (materials[m].task == wanted) {
                        previewSequence = storySlots + m;
                    }
                }
            }
        }
        
        // Per-sequence losses for printable batches (printed together after the
        // token preview, so they are easy to read without story data in between).
        char sequenceLabels[MIXED_MAX_SEQUENCES_PER_BATCH][192];
        float sequenceAvgLoss[MIXED_MAX_SEQUENCES_PER_BATCH];
        int sequenceNumPreds[MIXED_MAX_SEQUENCES_PER_BATCH];
        int numSequences = 0;
        
        // Stories only
        double batchTotalLoss = 0.0;
        int batchTotalPredictions = 0;
        
        for (int slot = 0; slot < storySlots; slot++) {
            int storyIndex = nextStoryFromStream(&stories);
            if (storyIndex < 0) {
                storiesLeft = false;
                break;
            }
            
            // Compute loss for every story (for the running story writing loss)
            char* label = sequenceLabels[numSequences];
            snprintf(label, sizeof(sequenceLabels[0]), "Story %d (file %d)", storyIndex, stories.loadedFileIndex);
            SequenceLossResult seqResult = processStorySequence(storyIndex, label, true,
                                                                slot == previewSequence);
            
            // Accumulate gradients (reset on first sequence in batch)
            accumulateGradientsFromLastTrainingStep(numSequences == 0);
            if (CONFIG_PLE) {
                addSequenceToBatchUniqueTokens(hostStoryTokens_storage + storyIndex * TOKENS_PER_STORY,
                                               hostRightEndIndices_storage[storyIndex]);
            }
            
            storyCumulativeLoss += seqResult.totalLoss;
            storyCumulativePredictions += seqResult.numPredictions;
            batchTotalLoss += seqResult.totalLoss;
            batchTotalPredictions += seqResult.numPredictions;
            sequenceAvgLoss[numSequences] = (seqResult.numPredictions > 0)
                ? (seqResult.totalLoss / seqResult.numPredictions) : 0.0f;
            sequenceNumPreds[numSequences] = seqResult.numPredictions;
            numSequences++;
        }
        
        if (numSequences == 0) {
            break;  // no stories left to train on
        }
        
        for (int m = 0; m < numMaterials; m++) {
            const MaterialSequence* material = &materials[m];
            snprintf(sequenceLabels[numSequences], sizeof(sequenceLabels[0]), "%s", material->label);
            // The loss is computed for every material sequence (not only in printed
            // batches) to keep a running loss per material task.
            SequenceLossResult seqResult = processTokenSequence(material->tokens, nullptr,
                                                                material->leftStartIndex, material->rightEndIndex,
                                                                material->label, materialBodyLabel(material->task), true,
                                                                storySlots + m == previewSequence);
            accumulateGradientsFromLastTrainingStep(numSequences == 0);
            if (CONFIG_PLE) {
                addSequenceToBatchUniqueTokens(material->tokens, material->rightEndIndex);
            }
            
            materialCumulativeLoss[material->task] += seqResult.totalLoss;
            materialCumulativePredictions[material->task] += seqResult.numPredictions;
            materialSequencesTrained[material->task]++;
            sequenceAvgLoss[numSequences] = (seqResult.numPredictions > 0)
                ? (seqResult.totalLoss / seqResult.numPredictions) : 0.0f;
            sequenceNumPreds[numSequences] = seqResult.numPredictions;
            numSequences++;
        }
        
        // Per-sequence losses for this batch (after the token preview above)
        if (shouldPrintThisBatch) {
            printf("\n--- Per-sequence losses (batch %d) ---\n", batchNumber);
            for (int s = 0; s < numSequences; s++) {
                printf("%s: loss %.4f (%d preds)\n", sequenceLabels[s], sequenceAvgLoss[s], sequenceNumPreds[s]);
            }
            globalCumulativeLoss += batchTotalLoss;
            globalCumulativePredictions += batchTotalPredictions;
        }
        
        // Apply optimizer after batch gradient accumulation (averaged over TRAINING_BATCH_SIZE)
        globalIterationCount++;
        float currentLR = getLearningRate(globalIterationCount);
        int batchTokenSize = CONFIG_PLE ? uploadBatchUniqueTokens() : 0;
        apply_adeamix_optimizer(globalIterationCount, currentLR, batchTokenSize);
        
        if (shouldPrintThisBatch) {
            float batchAvgLoss = (batchTotalPredictions > 0) ? (float)(batchTotalLoss / batchTotalPredictions) : 0.0f;
            float globalAvgLoss = (globalCumulativePredictions > 0) ? (float)(globalCumulativeLoss / globalCumulativePredictions) : 0.0f;
            printf("\n==== Batch %d complete (%s) | Batch loss: %.4f (%d preds) | Global loss: %.4f (%lld preds) | Iter %d (lr=%.6f) ====\n",
                   batchNumber, bookTaskName(bookTask), batchAvgLoss, batchTotalPredictions,
                   globalAvgLoss, globalCumulativePredictions, globalIterationCount, currentLR);
            
            printf("     Running losses: story writing %.4f (%lld preds)",
                   storyCumulativePredictions > 0 ? (float)(storyCumulativeLoss / storyCumulativePredictions) : 0.0f,
                   storyCumulativePredictions);
            for (int task = 0; task < NUM_MATERIAL_TASKS; task++) {
                if (materialCumulativePredictions[task] > 0) {
                    printf(" | %s %.4f (%lld preds)", materialTaskName((MaterialTask)task),
                           (float)(materialCumulativeLoss[task] / materialCumulativePredictions[task]),
                           materialCumulativePredictions[task]);
                }
            }
            double elapsed = wallClockSeconds() - trainingStart;
            double loadingSeconds = dataLoadTiming.fileLoadSeconds + dataLoadTiming.sequenceUploadSeconds;
            printf("\n     Data loading so far: %d files in %.1f s (incl. %.2f s copying story files to the GPU),"
                   " %lld sequence copies to the GPU in %.2f s (%.2f%% of the %.0f s since training started)\n",
                   dataLoadTiming.filesLoaded, dataLoadTiming.fileLoadSeconds, dataLoadTiming.storyFileGpuCopySeconds,
                   dataLoadTiming.sequencesUploaded, dataLoadTiming.sequenceUploadSeconds,
                   elapsed > 0.0 ? 100.0 * loadingSeconds / elapsed : 0.0, elapsed);
        }
        
        // Save model weights every SAVE_EVERY_N_ITERATIONS
        if (globalIterationCount > 0 && globalIterationCount % SAVE_EVERY_N_ITERATIONS == 0) {
            char saveFilePath[256];
            snprintf(saveFilePath, sizeof(saveFilePath), MODEL_SAVE_PATH, globalIterationCount);
            saveModelWeights(saveFilePath, globalIterationCount);
        }
        if (globalIterationCount > 0 && globalIterationCount % 64 == 0) {
            // Rest period after every 64 batches to let GPU cool down
            printf("Resting for 6 seconds...\n");
            sleep(6);
        }
    }
    
    saveFinalModelWeights(globalIterationCount);
    releaseTrainingHostStorage();
    materialsCleanup();
    
    printf("\n========================================\n");
    printf("Training Loop Complete\n");
    printf("Total story files processed: %d\n", stories.nextFileIndex - 1);
    printf("Total stories processed: %d\n", stories.totalStoriesLoaded);
    for (int task = 0; task < NUM_MATERIAL_TASKS; task++) {
        if (materialSequencesTrained[task] > 0) {
            printf("%s sequences trained: %d\n", materialTaskName((MaterialTask)task), materialSequencesTrained[task]);
        }
    }
    printf("Data loading: %d files in %.1f s (incl. %.2f s copying story files to the GPU), %lld sequence copies to the GPU in %.2f s\n",
           dataLoadTiming.filesLoaded, dataLoadTiming.fileLoadSeconds, dataLoadTiming.storyFileGpuCopySeconds,
           dataLoadTiming.sequencesUploaded, dataLoadTiming.sequenceUploadSeconds);
    printf("Optimizer iterations: %d\n", globalIterationCount);
    printf("========================================\n\n");
    
    return 0;
}

int runTrainingLoop(void) {
    if (CONFIG_MIXED_BATCHES) {
        return runMixedBatchTrainingLoop();
    }
    
    printf("\n========================================\n");
    printf("Starting Training Loop\n");
    printf("========================================\n\n");
    
    // Initialize instruct category metadata (used to build per-story prefixes).
    if (USE_INSTRUCT_DATA) {
        instructActive = (instructInit() == 0);
        if (!instructActive) {
            printf("Warning: Failed to initialize instruct metadata; disabling instruct prepend.\n");
        }
    }
    
    int fileIndex = 1;
    int totalStoriesProcessed = 0;
    int globalIterationCount = 0;  // Track total optimizer steps
    
    // Global cumulative loss tracking
    double globalCumulativeLoss = 0.0;
    long long globalCumulativePredictions = 0;
    
    // Iterate through all tokenizedStories_XXXX.json files
    while (true) {
        char filePath[512];
        getStoriesFilePath(fileIndex, filePath, sizeof(filePath));
        
        // Check if file exists
        if (!fileExists(filePath)) {
            printf("No more story files found (checked %s).\n", filePath);
            break;
        }
        
        // Load stories from this file
        int numStoriesLoaded = 0;
        int result = loadStoriesFromFile(filePath, fileIndex, &numStoriesLoaded);
        
        if (result != 0) {
            printf("Error loading stories from %s, skipping to next file.\n", filePath);
            fileIndex++;
            continue;
        }
        
        if (numStoriesLoaded == 0) {
            printf("No valid stories in %s, skipping to next file.\n", filePath);
            fileIndex++;
            continue;
        }
        
        totalStoriesProcessed += numStoriesLoaded;
        printf("Loaded %d stories from file %d. Total processed so far: %d\n", 
               numStoriesLoaded, fileIndex, totalStoriesProcessed);
        
        // Rest period after loading new JSON to let GPU cool down
        printf("Resting for 10 seconds...\n");
        sleep(10);
        
        // ====================================================================
        // TRAINING LOOP FOR THIS FILE'S STORIES
        // Process stories in batches of batchSize
        // ====================================================================
        
        int numBatches = (numStoriesLoaded + TRAINING_BATCH_SIZE - 1) / TRAINING_BATCH_SIZE;
        printf("Processing %d batches (batch size = %d)...\n", numBatches, TRAINING_BATCH_SIZE);
        
        for (int batchIdx = 0; batchIdx < numBatches; batchIdx++) {
            int batchStart = batchIdx * TRAINING_BATCH_SIZE;
            int batchEnd = batchStart + TRAINING_BATCH_SIZE;
            if (batchEnd > numStoriesLoaded) batchEnd = numStoriesLoaded;
            int currentBatchSize = batchEnd - batchStart;
            
            // Determine if we should print this batch (every N batches)
            bool shouldPrintThisBatch = (globalIterationCount % PRINT_EVERY_N_BATCHES == 0);
            
            if (shouldPrintThisBatch) {
                printf("\n==== Batch %d/%d (stories %d to %d) [iter %d] ====\n", 
                       batchIdx + 1, numBatches, batchStart, batchEnd - 1, globalIterationCount + 1);
            }
            
            double batchTotalLoss = 0.0;
            int batchTotalPredictions = 0;
            
            // Per-story losses for printable batches (printed together after the
            // token preview, so they are easy to read without story data in between).
            float storyAvgLoss[TRAINING_BATCH_SIZE];
            int storyNumPreds[TRAINING_BATCH_SIZE];
            
            // Inner loop: process each story in the batch
            for (int storyIdxInBatch = 0; storyIdxInBatch < currentBatchSize; storyIdxInBatch++) {
                int globalStoryIdx = batchStart + storyIdxInBatch;
                
                // Compute loss for every story in a printable batch, but only print the
                // token preview for the last story in the batch.
                bool isLastInBatch = (storyIdxInBatch == currentBatchSize - 1);
                bool printTokensThisStory = shouldPrintThisBatch && isLastInBatch;
                SequenceLossResult seqResult = processSequence(globalStoryIdx, shouldPrintThisBatch, printTokensThisStory);
                batchTotalLoss += seqResult.totalLoss;
                batchTotalPredictions += seqResult.numPredictions;
                
                if (shouldPrintThisBatch) {
                    storyAvgLoss[storyIdxInBatch] = (seqResult.numPredictions > 0)
                        ? (seqResult.totalLoss / seqResult.numPredictions) : 0.0f;
                    storyNumPreds[storyIdxInBatch] = seqResult.numPredictions;
                }
                
                // Accumulate gradients (reset on first item in batch)
                bool isFirstInBatch = (storyIdxInBatch == 0);
                accumulateGradientsFromLastTrainingStep(isFirstInBatch);
                
                // Wait for user keypress before continuing (commented out for fast training)
                // waitForKeypress();
            }
            
            // Per-story losses for this batch (after the token preview above)
            if (shouldPrintThisBatch) {
                printf("\n--- Per-story losses (batch %d) ---\n", batchIdx + 1);
                for (int s = 0; s < currentBatchSize; s++) {
                    printf("Story %d: loss %.4f (%d preds)\n",
                           batchStart + s, storyAvgLoss[s], storyNumPreds[s]);
                }
            }
            
            // Update global cumulative loss (sampled: only from printed batches)
            if (shouldPrintThisBatch) {
                globalCumulativeLoss += batchTotalLoss;
                globalCumulativePredictions += batchTotalPredictions;
            }
            
            // Apply optimizer after batch gradient accumulation
            globalIterationCount++;
            float currentLR = getLearningRate(globalIterationCount);

            // For CONFIG_PLE: accumulate the unique token indices touched across all of the
            // batch's sequences (positions 0..rightEndIndex, matching grad_ple_embeddings)
            // and upload them once so the optimizer only updates the PLE embedding rows that
            // actually received gradient this batch.
            int batchTokenSize = 0;
            if (CONFIG_PLE) {
                for (int s = batchStart; s < batchEnd; s++) {
                    addSequenceToBatchUniqueTokens(hostStoryTokens_storage + s * TOKENS_PER_STORY, hostRightEndIndices_storage[s]);
                }
                batchTokenSize = uploadBatchUniqueTokens();
            }

            apply_adeamix_optimizer(globalIterationCount, currentLR, batchTokenSize);
            
            if (shouldPrintThisBatch) {
                float batchAvgLoss = (batchTotalPredictions > 0) ? (float)(batchTotalLoss / batchTotalPredictions) : 0.0f;
                float globalAvgLoss = (globalCumulativePredictions > 0) ? (float)(globalCumulativeLoss / globalCumulativePredictions) : 0.0f;
                printf("\n==== Batch %d complete | Batch loss: %.4f (%d preds) | Global loss: %.4f (%lld preds) | Iter %d (lr=%.6f) ====\n", 
                       batchIdx + 1, batchAvgLoss, batchTotalPredictions, globalAvgLoss, globalCumulativePredictions, globalIterationCount, currentLR);
            }
            
            // Save model weights every SAVE_EVERY_N_ITERATIONS
            if (globalIterationCount > 0 && globalIterationCount % SAVE_EVERY_N_ITERATIONS == 0) {
                char saveFilePath[256];
                snprintf(saveFilePath, sizeof(saveFilePath), MODEL_SAVE_PATH, globalIterationCount);
                saveModelWeights(saveFilePath, globalIterationCount);
            }
            if (globalIterationCount > 0 && globalIterationCount % 64 == 0) {
                // Rest period after every 64 batches to let GPU cool down
                printf("Resting for 6 seconds...\n");
                sleep(6);
            }
        }
        
        printf("Finished processing file %d.\n\n", fileIndex);
        
        // Move to next file
        fileIndex++;
    }
    
    saveFinalModelWeights(globalIterationCount);
    releaseTrainingHostStorage();
    
    printf("\n========================================\n");
    printf("Training Loop Complete\n");
    printf("Total files processed: %d\n", fileIndex - 1);
    printf("Total stories processed: %d\n", totalStoriesProcessed);
    printf("========================================\n\n");
    
    return 0;
}
