/*
Implements a simple logger that writes log files in the output directory.
The Logger object is stateless and uses append mode to write to log files.
*/
#ifndef LOGGER_H
#define LOGGER_H

#include <assert.h>
#include <stdio.h>
#include <string.h>
// defines: fopenCheck, freadCheck, fcloseCheck, fseekCheck, mallocCheck
#include "utils.h"

typedef struct {
    int active;
    char output_log_file[512];
    char output_log_dir[512];  // stored to build per-step eval log paths
} Logger;

void logger_init(Logger *logger, const char *log_dir, int process_rank, int resume) {
    // currently, only rank 0 writes logs
    logger->active = 0;
    logger->output_log_dir[0] = '\0';
    if (log_dir != NULL && process_rank == 0) {
        logger->active = 1;
        assert(strlen(log_dir) < 500); // being a bit lazy, could relax later
        snprintf(logger->output_log_file, 512, "%s/main.log", log_dir);
        snprintf(logger->output_log_dir, 512, "%s", log_dir);
        if (resume == 0) {
            // wipe any existing logfile clean if we're starting fresh
            FILE *logfile = fopenCheck(logger->output_log_file, "w");
            fclose(logfile);
        }
    }
}

void logger_log_eval(Logger *logger, int step, float val) {
    if (logger->active == 1) {
        FILE *logfile = fopenCheck(logger->output_log_file, "a");
        fprintf(logfile, "s:%d eval:%.4f\n", step, val);
        fclose(logfile);
    }
}

void logger_log_val(Logger *logger, int step, float val_loss) {
    if (logger->active == 1) {
        FILE *logfile = fopenCheck(logger->output_log_file, "a");
        fprintf(logfile, "s:%d tel:%.4f\n", step, val_loss);
        fclose(logfile);
    }
}

void logger_log_train(Logger *logger, int step, float train_loss, float learning_rate, float grad_norm) {
    if (logger->active == 1) {
        FILE *logfile = fopenCheck(logger->output_log_file, "a");
        fprintf(logfile, "s:%d trl:%.4f lr:%.6f norm:%.2f\n", step, train_loss, learning_rate, grad_norm);
        fclose(logfile);
    }
}

// Writes one JSON line per example to <output_log_dir>/hellaswag_XXXXXXXX.jsonl.
// completions is an array of 4 C-strings. label and prediction are 0-indexed.
// predicted_token_logprobs_json is a pre-built JSON array string like:
//   [{"token":" quick","logprob":-2.31},{"token":" brown","logprob":-4.12},...]
// Only active (rank 0) loggers write; inactive slots (prediction == -1) are skipped.
void logger_log_hellaswag_sample(Logger *logger, int step,
        const char* context, const char* completions[4],
        int label, int prediction,
        const char* predicted_token_logprobs_json) {
    if (logger->active != 1) { return; }
    if (prediction == -1) { return; } // inactive batch slot, skip

    char eval_log_file[600]; // 600 = 512 dir buffer max (< 500 enforced) + overhead for filename
    snprintf(eval_log_file, 600, "%s/hellaswag_%08d.jsonl", logger->output_log_dir, step);
    FILE *logfile = fopenCheck(eval_log_file, "a");

    // Write a single JSON object per line.
    // Escape backslashes and double-quotes in each string field.
    #define WRITE_ESCAPED(f, s) do { \
        const char *_p = (s); \
        while (_p && *_p) { \
            if (*_p == '"' || *_p == '\\') fputc('\\', (f)); \
            /* replace raw newlines/tabs so JSON stays single-line */ \
            if (*_p == '\n') { fputc('\\', (f)); fputc('n', (f)); } \
            else if (*_p == '\r') { /* skip CR */ } \
            else if (*_p == '\t') { fputc('\\', (f)); fputc('t', (f)); } \
            else fputc(*_p, (f)); \
            _p++; \
        } \
    } while(0)

    fprintf(logfile, "{\"step\":%d,\"context\":\"", step);
    WRITE_ESCAPED(logfile, context);
    fprintf(logfile, "\",\"completions\":[");
    for (int c = 0; c < 4; c++) {
        fprintf(logfile, "\"");
        WRITE_ESCAPED(logfile, completions[c]);
        fprintf(logfile, "\"%s", c < 3 ? "," : "");
    }
    // predicted_token_logprobs_json is already a valid JSON array, insert it directly
    fprintf(logfile, "],\"label\":%d,\"prediction\":%d,\"correct\":%s,"
                     "\"predicted_token_logprobs\":%s}\n",
            label, prediction, (label == prediction) ? "true" : "false",
            predicted_token_logprobs_json ? predicted_token_logprobs_json : "[]");
    #undef WRITE_ESCAPED

    fclose(logfile);
}

#endif