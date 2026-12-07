function sharp_EEG_preprocessing(inputFolder, outputFolder, targetCondition, participantIndex)
% SLURM array entry point: processes one participant for one condition.

%% ========================================================================
%  EEGLAB PREPROCESSING PIPELINE (BrainVision input, batch)
%  Input: 96-channel resting-state EEG, 500 Hz, BrainVision
%  Cz-referenced (reconstructed at re-referencing)
%
%  Specialized for McLean1000 alternating 1-min EO/EC entropy analysis
%
%  Loops over ALL participants found in inputFolder for one fixed
%  condition (targetCondition).
%
% ========================================================================
%
%  Input: BrainVision BrainRecorder files (.vhdr, with matching .eeg and
%  .vmrk in the same folder), loaded via pop_loadbv, which reads embedded
%  channel coordinates automatically.
%
%  Pipeline steps:
%   1. Manually set input/output folders, target condition    [config]
%   2. Setup log and tracking file                       [setup block]
%   3. Find all participants with recordings for the selected condition
%   4. Reject recordings under minDurationSec
%   4b. Course edge trim
%   5. Highpass filter (with fir/iir filterImplementation config toggle)
%   6. DFT-style line-noise removal
%   7. Lowpass filter (with fir/iir toggle)
%   8. Edge-burst detection/trim: adaptively scans inward from each edge
%      of the filtered recording, trims to the last detected noisy
%      window per edge (up to edgeMaxTrimSec), then rejects the
%      recording outright if what remains is under minDurationSec
%   9. Concatenate repeat recordings
%  10. DC correction
%  11. Reject severe bad channels: flatline -> kurtosis -> RANSAC-based
%      correlation
%  12. ICA + automatic artifact component rejection (ICLabel)
%  13. Re-reference to common average, reconstructing Cz
%
%  Requires: EEGLAB, with the ICLabel, bva-io, and clean_rawdata plugins
%  installed.
% ========================================================================

clc;
addpath(genpath('')); % toolbox path

%% ================= 1. USER CONFIGURATION (SET MANUALLY) =================

if nargin < 1 || isempty(inputFolder)
    inputFolder = ''; % raw EEG
end
if nargin < 2 || isempty(outputFolder)
    outputFolder = '';
end
if nargin < 3 || isempty(targetCondition)
    targetCondition = ''; % EO or EC
end
if nargin < 4 || isempty(participantIndex)
    taskIDText = getenv('SLURM_ARRAY_TASK_ID'); % for slurm
    if isempty(taskIDText)
        error('participantIndex is required outside a SLURM array job.');
    end
    participantIndex = str2double(taskIDText) + 1;
end

inputFolder = char(inputFolder);
outputFolder = char(outputFolder);
targetCondition = upper(char(targetCondition));
if ~ismember(targetCondition, {'EO', 'EC'})
    error('targetCondition must be EO or EC.');
end
validateattributes(participantIndex, {'numeric'}, {'scalar', 'integer', 'positive'});
dryRun = strcmp(getenv('EEG_DRY_RUN'), '1');

% Optional: restrict processing to a specific list of input .vhdr
specificFilesToRun = {};

% Expected recording parameters (used for sanity-check warnings only)
expectedSampleRate  = 500;   % Hz
expectedNumChannels = 95;    % Cz is reconstructed at Step 13

% Cz reconstruction reference location
czReflocStruct.labels     = '1';
czReflocStruct.theta      = 0;
czReflocStruct.radius     = 0;
czReflocStruct.X          = 0;
czReflocStruct.Y          = 0;
czReflocStruct.Z          = 1;
czReflocStruct.sph_theta  = 0;
czReflocStruct.sph_phi    = 90;
czReflocStruct.sph_radius = 1;
czReflocStruct.type       = '';
czReflocStruct.ref        = '';

% Resumability
% Set false to force a fresh rerun that reprocesses everything regardless of prior CSVs.
resumeFromExisting = true;

% Processing parameters
minDurationSec    = 30;    % reject recordings shorter than this (seconds)

% Automated + adaptive edge burst detection/trimming
edgeCheckWindowSec = 1;    % window size for the variance statistic (seconds)
edgeBurstThreshold = 3;    % trim if window variance > this x baseline median variance
edgeMaxTrimSec     = 20;   % maximum trim allowed per edge (seconds)

% Coarse pre-filter edge trim 
coarseTrimEnable         = true;
coarseTrimCheckWindowSec = 1;
coarseTrimThreshold      = 10;   % trip only on an extreme event (10x baseline variance)
coarseTrimMaxTrimSec     = 20;   % (seconds) same ceiling as the post-filter pass

% Highpass/lowpass filter implementation
filterImplementation = 'iir';   % 'fir' or 'iir';

iirHighpassOrder = 2;
iirLowpassOrder  = 4;
iirPadMultiplier = 4; % mirror-pad length = this x the filter's measured settling length
iirTaperFrac     = 0.25; % outer fraction of each pad that is cosine-tapered to zero

% Whole-recording bad-segment detection: catches simultaneous, sustained
% failure across many channels ANYWHERE in a recording
% This check runs per-recording, BEFORE concatenation

% Flags a channel as bad in a given window if that window's variance is
% far above OR far below THAT CHANNEL's own recording-wide median
% variance.

badRecCheckWindowSec      = 1;     % window size for the variance statistic (seconds)
badRecHighVarThreshold    = 3;     % channel flagged bad-high in a window if variance
                                    % > this x that channel's own recording-median variance
badRecLowVarThreshold     = 0.1;   % channel flagged bad-low (flat/near-dead) in a window
                                    % if variance < this x that channel's own recording-median
badRecChannelFracThreshold = 0.15; % recording flagged if MORE than this fraction of
                                    % channels are simultaneously bad, sustained
badRecMinBadDurationSec   = 10;    % ...for at least this many CONSECUTIVE seconds
hpCutoffHz        = 0.05;  % highpass filter cutoff

ransacDecisionHighpassHz = 1.0;   % highpass applied to a SEPARATE, temporary
                            % copy of the data used only for the RANSAC
                            % correlation DECISION (Step 11c), not the
                            % real pipeline data; see Step 11c comments.


ransacHuberThresholdUV = 25;   % Huber-mean re-referencing threshold (microvolts)
                            % for that same decision copy, via pop_reref's
                            % built-in 'huber' option
lpCutoffHz        = 100;   % lowpass filter cutoff

% DFT-style line-noise removal
dftFreqs = [59.99 60.00 60.01 60.02 60.03 60.04];
kurtosisThreshold = 5; % SD threshold for bad-channel rejection

% Bad-channel rejection: flatline -> kurtosis -> RANSAC-based correlation
% via clean_artifacts 

corrThreshold        = 0.8;   % min acceptable correlation with robust neighbor estimate
lineNoiseThreshold   = 4;     % NOTE: not currently passed to clean_artifacts (see comment above); LineNoiseCriterion is hardcoded 'off' in the call itself
corrWindowLengthSec  = 5;     % NOTE: not part of interface
maxBrokenTimeFraction = 0.6;  % ChannelCriterionMaxBadTime: max fraction of the recording a
                               % channel may fail the correlation check before being rejected
                               % outright; raised from clean_artifacts' 0.5 default (documented
                               % reasonable range: 0.15 very aggressive to 0.6 very lax)
ransacNumSamples     = 50;    % NOTE: IS a confirmed real clean_artifacts parameter (NumSamples,
                               % default 50, matches here), but affects RANSAC estimate stability
                               % rather than strictness, so intentionally left unwired/unused
ransacSubsetSize     = 0.25;  % NOTE: not part of clean_artifacts' confirmed interface; unused
maxFlatlineDurationSec = 5;   % max tolerated flatline duration (clean_flatlines default)
maxFlatlineJitter    = 20;    % max jitter during flatlines, as a multiple of eps (default)

% ICLabel auto-rejection probability thresholds (0 to 1)
icaEyeThreshold    = 0.85;
icaHeartThreshold  = 0.85;
icaMuscleThreshold = 0.85;

% ICA reproducibility and convergence
icaSeed     = 42;
icaMaxSteps = 1024;

% NOTE: ICLabel performs best when EEG.chanlocs contains valid electrode
% positions. If your input files do not already have channel locations
% attached, load them inside loadEEGFile() before this pipeline is run,
% e.g. EEG = pop_chanedit(EEG, 'lookup', 'your_montage_file.elp');

%% ================= EEGLAB / plugin checks =================

if isempty(which('eeglab'))
    error('EEGLAB not found on the MATLAB path. Add EEGLAB and try again.');
end
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui');

requiredPlugins = {'pop_iclabel', 'pop_icflag', 'pop_loadbv', ...
    'clean_channels', 'clean_flatlines', 'clean_artifacts'};
for i = 1:numel(requiredPlugins)
    if isempty(which(requiredPlugins{i}))
        error(['Required EEGLAB plugin function "%s" not found. Install ' ...
               'ICLabel, bva-io, and clean_rawdata (which provides ' ...
               'clean_flatlines/clean_channels/clean_artifacts) via the ' ...
               'EEGLAB Plugin Manager.'], ...
               requiredPlugins{i});
    end
end

if strcmp(filterImplementation, 'iir') && isempty(which('butter'))
    error(['filterImplementation is set to ''iir'', which requires butter() ' ...
           'from the Signal Processing Toolbox, not found on the path. Install ' ...
           'the toolbox, or set filterImplementation = ''fir'' to use the ' ...
           'original pop_eegfiltnew path instead.']);
end


%% ================= 2. Setup log and tracking file =================

if ~exist(outputFolder, 'dir')
    mkdir(outputFolder);
end

runTimestamp = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
[~, uniqueRunID] = fileparts(tempname);
runIdentifier = sprintf('%s_%s_p%03d_job%s_task%s_%s', ...
    runTimestamp, targetCondition, participantIndex, ...
    getenv('SLURM_JOB_ID'), getenv('SLURM_ARRAY_TASK_ID'), uniqueRunID);
logFilePath = fullfile(outputFolder, ['processing_log_' runIdentifier '.txt']);
trackingFilePath = fullfile(outputFolder, ['tracking_summary_' runIdentifier '.csv']);

fid = fopen(trackingFilePath, 'w');
fprintf(fid, 'Timestamp,Level,ParticipantID,Condition,Field,Value\n');
fclose(fid);

diary(logFilePath);
diary on;

logMsg(logFilePath, 'Pipeline started.');
logMsg(logFilePath, sprintf('Input folder: %s', inputFolder));
logMsg(logFilePath, sprintf('Output folder: %s', outputFolder));
logMsg(logFilePath, sprintf('Target condition: %s', targetCondition));


%% ================= 3. Find all participants for this condition =================

% .vhdr is treated as a recording's entry point
recordingExtensions = {'.vhdr'};

allFiles = dir(fullfile(inputFolder, '*.*'));
allFiles = allFiles(~[allFiles.isdir]);

keepFile = false(size(allFiles));
for i = 1:numel(allFiles)
    [~, ~, ext] = fileparts(allFiles(i).name);
    keepFile(i) = ismember(lower(ext), recordingExtensions);
end
allFiles = allFiles(keepFile);

% Optional restriction to a specific file list (specificFilesToRun).
% A requested file that's genuinely missing from inputFolder gets flagged.
if ~isempty(specificFilesToRun)
    actualNames = {allFiles.name};
    keepSpecific = ismember(actualNames, specificFilesToRun);
    allFiles = allFiles(keepSpecific);

    notFoundFiles = setdiff(specificFilesToRun, actualNames);
    if ~isempty(notFoundFiles)
        logMsg(logFilePath, sprintf('WARNING: specificFilesToRun requested file(s) not found in inputFolder: %s', ...
            strjoin(notFoundFiles, ', ')));
    end

    logMsg(logFilePath, sprintf('Restricting to %d specified file(s) (specificFilesToRun set).', numel(allFiles)));
end

fileList       = {};
participantIDs = {};

for i = 1:numel(allFiles)
    [condition, participantID] = parseFileInfo(allFiles(i).name);

    if isempty(condition) || isempty(participantID)
        logMsg(logFilePath, sprintf('SKIPPED (unparseable filename): %s', allFiles(i).name));
        continue;
    end
    if ~strcmp(condition, targetCondition)
        continue;
    end

    fileList{end+1}       = fullfile(inputFolder, allFiles(i).name); 
    participantIDs{end+1} = participantID;                         
end

uniqueParticipants    = unique(participantIDs);
numUniqueParticipants = numel(uniqueParticipants);

logMsg(logFilePath, sprintf('Found %d unique participant(s) with %s recordings.', ...
    numUniqueParticipants, targetCondition));
appendTrackingRow(trackingFilePath, 'Dataset', '', targetCondition, ...
    'NumUniqueParticipants', numUniqueParticipants);

if numUniqueParticipants == 0
    logMsg(logFilePath, sprintf('ERROR: no participants found with %s recordings in %s.', ...
        targetCondition, inputFolder));
    diary off;
    error('No participants found with %s recordings.', targetCondition);
end

if participantIndex > numUniqueParticipants
    diary off;
    error('EEG:ParticipantIndexOutOfRange', ...
        'Participant index %d exceeds the %d participants found for %s.', ...
        participantIndex, numUniqueParticipants, targetCondition);
end

% Resume support: scan of every tracking_summary_*.csv already in outputFolder.

if resumeFromExisting
    completedParticipants = findCompletedParticipants(outputFolder);
    logMsg(logFilePath, sprintf(['Resume check: found %d already-completed participant/condition ' ...
        'combination(s) from prior tracking CSV(s) in this output folder.'], completedParticipants.Count));
else
    completedParticipants = containers.Map('KeyType', 'char', 'ValueType', 'logical');
end



for p = participantIndex

    thisParticipant = uniqueParticipants{p};
    thisCondition   = targetCondition;

    logMsg(logFilePath, sprintf('=== Participant %d of %d: %s ===', ...
        p, numUniqueParticipants, thisParticipant));

    participantFileIdx = strcmp(participantIDs, thisParticipant);
    condFiles = fileList(participantFileIdx);

    logMsg(logFilePath, sprintf('Found %d recording(s) for %s/%s.', ...
        numel(condFiles), thisParticipant, thisCondition));
    appendTrackingRow(trackingFilePath, 'Recording', thisParticipant, thisCondition, ...
        'NumRecordingsFound', numel(condFiles));

    if isempty(condFiles)
        % defensive check
        logMsg(logFilePath, sprintf('SKIPPED %s/%s: no recordings (unexpected).', ...
            thisParticipant, thisCondition));
        appendTrackingRow(trackingFilePath, 'Recording', thisParticipant, thisCondition, ...
            'ProcessingStatus', 'Skipped: no recordings (unexpected)');
        continue;  % next participant
    end

    if dryRun
        logMsg(logFilePath, sprintf('DRY RUN: participant index %d selects %s/%s (%d recordings); no preprocessing performed.', ...
            p, thisParticipant, thisCondition, numel(condFiles)));
        continue;
    end

    resumeKey = [thisParticipant '|' thisCondition];
    if resumeFromExisting && completedParticipants.isKey(resumeKey)
        logMsg(logFilePath, sprintf(['SKIPPED %s/%s: already completed in a prior run (found a ' ...
            'ProcessingStatus=Complete row in an existing tracking CSV in this output folder).'], ...
            thisParticipant, thisCondition));
        appendTrackingRow(trackingFilePath, 'Recording', thisParticipant, thisCondition, ...
            'ProcessingStatus', 'Skipped: already completed (resumed)');
        continue;  % next participant
    end


%% ================= Main processing (Steps 4-12) =================

try
    logMsg(logFilePath, sprintf('--- Processing %s / %s (%d recording(s)) ---', ...
        thisParticipant, thisCondition, numel(condFiles)));

    loadedSets = {};

    % Tracks each recording's post-trim sample count and label
    recordingBoundaryLabels  = {};
    recordingSampleCounts    = [];
    recordingBoundaryIndices = [];   % sequential recording number (1,2,3,...) per participant/condition

    for f = 1:numel(condFiles)

                thisFile = condFiles{f};
                [~, thisBaseName, ~] = fileparts(thisFile);
                EEG = loadEEGFile(thisFile);

                if EEG.srate ~= expectedSampleRate
                    logMsg(logFilePath, sprintf('WARNING: %s has sample rate %d Hz (expected %d Hz).', ...
                        thisFile, EEG.srate, expectedSampleRate));
                end
                if EEG.nbchan ~= expectedNumChannels
                    logMsg(logFilePath, sprintf('WARNING: %s has %d channels (expected %d).', ...
                        thisFile, EEG.nbchan, expectedNumChannels));
                end

                % --- Step 4: reject recordings under minDurationSec ---
                durationSec = EEG.pnts / EEG.srate;
                if durationSec < minDurationSec
                    logMsg(logFilePath, sprintf('REJECTED (duration %.1fs < %ds): %s', ...
                        durationSec, minDurationSec, thisFile));
                    appendTrackingRow(trackingFilePath, 'Recording', thisParticipant, thisCondition, ...
                        'RejectedShortDuration', thisFile);
                    continue;
                end

                % --- Step 4b: coarse edge trim on RAW data

                if coarseTrimEnable
                    [EEG, coarseTrimInfo] = trimEdgeBursts(EEG, coarseTrimCheckWindowSec, ...
                        coarseTrimThreshold, coarseTrimMaxTrimSec);
                    if coarseTrimInfo.trimStart || coarseTrimInfo.trimEnd
                        edgeLabel = '';
                        if coarseTrimInfo.trimStart, edgeLabel = [edgeLabel sprintf('start(%.1fs) ', coarseTrimInfo.startTrimmedSec)]; end
                        if coarseTrimInfo.trimEnd,   edgeLabel = [edgeLabel sprintf('end(%.1fs)', coarseTrimInfo.endTrimmedSec)];      end
                        logMsg(logFilePath, sprintf('%s/%s rec%d: coarse pre-filter trim %s.', ...
                            thisParticipant, thisCondition, f, strtrim(edgeLabel)));
                        appendTrackingRow(trackingFilePath, 'Recording', thisParticipant, thisCondition, ...
                            sprintf('CoarsePreFilterTrimmed_rec%d', f), sprintf('%s (start=%.1fs, end=%.1fs)', ...
                            thisFile, coarseTrimInfo.startTrimmedSec, coarseTrimInfo.endTrimmedSec));
                    end

                    coarseTrimDurationSec = EEG.pnts / EEG.srate;
                    if coarseTrimDurationSec < minDurationSec
                        logMsg(logFilePath, sprintf('REJECTED (post-coarse-trim duration %.1fs < %ds): %s', ...
                            coarseTrimDurationSec, minDurationSec, thisFile));
                        appendTrackingRow(trackingFilePath, 'Recording', thisParticipant, thisCondition, ...
                            'RejectedShortDuration_PostCoarseTrim', thisFile);
                        continue;
                    end
                end

                % --- Step 5: highpass filter ---

                switch filterImplementation
                    case 'fir'
                        EEG = pop_eegfiltnew(EEG, 'locutoff', hpCutoffHz, 'minphase', 0);
                    case 'iir'
                        [EEG, hpFiltInfo] = filterEEGZeroPhaseIIR(EEG, hpCutoffHz, 'high', ...
                            iirHighpassOrder, iirPadMultiplier, iirTaperFrac);
                        if hpFiltInfo.padClipped
                            logMsg(logFilePath, sprintf(['WARNING: %s/%s rec%d: IIR highpass pad ' ...
                                'clipped to %.1fs (recording too short for the full %.1fs calibrated pad).'], ...
                                thisParticipant, thisCondition, f, ...
                                hpFiltInfo.padSamples / EEG.srate, hpFiltInfo.padSamplesRequested / EEG.srate));
                        end
                        if hpFiltInfo.settlingSearchExhausted
                            logMsg(logFilePath, sprintf(['WARNING: %s/%s rec%d: IIR highpass settling search ' ...
                                'hit its 600s ceiling without finding genuine settling; the pad length itself ' ...
                                '(not just whether it got clipped) is an UNDERESTIMATE. Consider a lower ' ...
                                'iirHighpassOrder or a higher hpCutoffHz.'], ...
                                thisParticipant, thisCondition, f));
                        end
                    otherwise
                        error('Unknown filterImplementation: %s', filterImplementation);
                end

                % --- Step 6: DFT-style line-noise removal ---

                EEG = dftLineNoiseRemoval(EEG, dftFreqs);

                % --- Step 7: lowpass filter ---
                switch filterImplementation
                    case 'fir'
                        EEG = pop_eegfiltnew(EEG, 'hicutoff', lpCutoffHz, 'minphase', 0);
                    case 'iir'
                        [EEG, lpFiltInfo] = filterEEGZeroPhaseIIR(EEG, lpCutoffHz, 'low', ...
                            iirLowpassOrder, iirPadMultiplier, iirTaperFrac);
                        if lpFiltInfo.padClipped
                            logMsg(logFilePath, sprintf(['WARNING: %s/%s rec%d: IIR lowpass pad ' ...
                                'clipped to %.1fs (recording too short for the full %.1fs calibrated pad).'], ...
                                thisParticipant, thisCondition, f, ...
                                lpFiltInfo.padSamples / EEG.srate, lpFiltInfo.padSamplesRequested / EEG.srate));
                        end
                        if lpFiltInfo.settlingSearchExhausted
                            logMsg(logFilePath, sprintf(['WARNING: %s/%s rec%d: IIR lowpass settling search ' ...
                                'hit its 600s ceiling without finding genuine settling; the pad length itself ' ...
                                '(not just whether it got clipped) is an UNDERESTIMATE. Consider a lower ' ...
                                'iirLowpassOrder.'], ...
                                thisParticipant, thisCondition, f));
                        end
                end

                % --- Step 8: edge burst check/trim
                [EEG, trimInfo] = trimEdgeBursts(EEG, edgeCheckWindowSec, edgeBurstThreshold, edgeMaxTrimSec);
                if trimInfo.trimStart || trimInfo.trimEnd
                    edgeLabel = '';
                    if trimInfo.trimStart, edgeLabel = [edgeLabel sprintf('start(%.1fs) ', trimInfo.startTrimmedSec)]; end
                    if trimInfo.trimEnd,   edgeLabel = [edgeLabel sprintf('end(%.1fs)', trimInfo.endTrimmedSec)];      end
                    logMsg(logFilePath, sprintf('%s/%s rec%d: trimmed %s.', ...
                        thisParticipant, thisCondition, f, strtrim(edgeLabel)));
                    appendTrackingRow(trackingFilePath, 'Recording', thisParticipant, thisCondition, ...
                        sprintf('EdgeTrimmed_rec%d', f), sprintf('%s (start=%.1fs, end=%.1fs)', ...
                        thisFile, trimInfo.startTrimmedSec, trimInfo.endTrimmedSec));
                end

                postTrimDurationSec = EEG.pnts / EEG.srate;
                if postTrimDurationSec < minDurationSec
                    logMsg(logFilePath, sprintf('REJECTED (post-trim duration %.1fs < %ds): %s', ...
                        postTrimDurationSec, minDurationSec, thisFile));
                    appendTrackingRow(trackingFilePath, 'Recording', thisParticipant, thisCondition, ...
                        'RejectedShortDuration_PostTrim', thisFile);
                    continue;
                end

                % --- Whole-recording bad-segment check
                [isBadRecording, badRecInfo] = detectBadRecording(EEG, badRecCheckWindowSec, ...
                    badRecHighVarThreshold, badRecLowVarThreshold, badRecChannelFracThreshold, ...
                    badRecMinBadDurationSec);
                if isBadRecording
                    logMsg(logFilePath, sprintf(['REJECTED (whole-recording bad segment: %.0f%% of channels ' ...
                        'simultaneously bad from %.1fs-%.1fs): %s'], ...
                        100*badRecInfo.fracBad, badRecInfo.startSec, badRecInfo.endSec, thisFile));
                    appendTrackingRow(trackingFilePath, 'Recording', thisParticipant, thisCondition, ...
                        'RejectedBadSegment', sprintf('%s (%.0f%% channels, %.1fs-%.1fs)', ...
                        thisFile, 100*badRecInfo.fracBad, badRecInfo.startSec, badRecInfo.endSec));
                    continue;
                end

                recordingBoundaryLabels{end+1} = thisBaseName; %#ok<AGROW>
                recordingSampleCounts(end+1)   = EEG.pnts;     %#ok<AGROW>
                recordingBoundaryIndices(end+1) = f;           %#ok<AGROW>

                loadedSets{end+1} = EEG; %#ok<AGROW>
            end

            if isempty(loadedSets)
                logMsg(logFilePath, sprintf('SKIPPED %s / %s: no recordings survived the duration check.', ...
                    thisParticipant, thisCondition));
                appendTrackingRow(trackingFilePath, 'Recording', thisParticipant, thisCondition, ...
                    'ProcessingStatus', 'Skipped: no valid recordings');
                continue;  % next participant
            end

            % --- Step 9: concatenate repeat recordings ---
            if numel(loadedSets) > 1
                EEGarray = [loadedSets{:}];
                EEG = pop_mergeset(EEGarray, 1:numel(EEGarray));
            else
                EEG = loadedSets{1};
            end

            % Recording boundaries
            cumSamples   = cumsum(recordingSampleCounts);
            startSamples = [1, cumSamples(1:end-1) + 1];
            endSamples   = cumSamples;

            boundariesFileName = sprintf('%s_%s_recording_boundaries.csv', thisParticipant, thisCondition);
            boundariesFilePath = fullfile(outputFolder, boundariesFileName);
            bfid = fopen(boundariesFilePath, 'w');
            fprintf(bfid, 'SubjectID,Condition,Recording,StartSample,EndSample,NumSamples,StartSec,EndSec,DurationSec\n');
            for r = 1:numel(recordingBoundaryLabels)
                startSec = (startSamples(r) - 1) / EEG.srate;
                endSec   = (endSamples(r)   - 1) / EEG.srate;
                fprintf(bfid, '%s,%s,%d,%d,%d,%d,%.4f,%.4f,%.4f\n', ...
                    thisParticipant, thisCondition, recordingBoundaryIndices(r), ...
                    startSamples(r), endSamples(r), ...
                    recordingSampleCounts(r), startSec, endSec, endSec - startSec);
            end
            fclose(bfid);

            logMsg(logFilePath, sprintf('%s/%s: wrote recording boundaries to %s.', ...
                thisParticipant, thisCondition, boundariesFilePath));
            appendTrackingRow(trackingFilePath, 'Recording', thisParticipant, thisCondition, ...
                'RecordingBoundariesFile', boundariesFileName);

            % --- Step 10: DC correction
            EEG.data = double(EEG.data) - mean(double(EEG.data), 2);
            EEG = eeg_checkset(EEG);

            % --- Step 11a: reject flat-lined channels
            origLabelsFlat = {EEG.chanlocs.labels};
            EEG = clean_flatlines(EEG, maxFlatlineDurationSec, maxFlatlineJitter);
            newLabelsFlat = {EEG.chanlocs.labels};
            rejectedFlatlineLabels = setdiff(origLabelsFlat, newLabelsFlat, 'stable');

            logMsg(logFilePath, sprintf('%s/%s: removed %d flat-lined channel(s) [%s].', ...
                thisParticipant, thisCondition, numel(rejectedFlatlineLabels), ...
                strjoin(rejectedFlatlineLabels, ', ')));
            appendTrackingRow(trackingFilePath, 'Participant', thisParticipant, thisCondition, ...
                'BadChannelsRemoved_Flatline', strjoin(rejectedFlatlineLabels, ';'));

            % --- Step 11b: reject severe bad channels (kurtosis) ---
            origLabels = {EEG.chanlocs.labels};
            elecCandidates = 1:EEG.nbchan;

            [EEG, indelec] = pop_rejchan(EEG, 'elec', elecCandidates, ...
                'threshold', kurtosisThreshold, 'norm', 'on', 'measure', 'kurt');

            newLabels = {EEG.chanlocs.labels};
            rejectedChannelLabels = setdiff(origLabels, newLabels, 'stable');

            logMsg(logFilePath, sprintf('%s/%s: pop_rejchan flagged indices [%s] (cross-check against labels below).', ...
                thisParticipant, thisCondition, mat2str(indelec)));

            logMsg(logFilePath, sprintf('%s/%s: removed %d bad channel(s) [%s].', ...
                thisParticipant, thisCondition, numel(rejectedChannelLabels), ...
                strjoin(rejectedChannelLabels, ', ')));
            appendTrackingRow(trackingFilePath, 'Participant', thisParticipant, thisCondition, ...
                'BadChannelsRemoved_Kurtosis', strjoin(rejectedChannelLabels, ';'));
            appendTrackingRow(trackingFilePath, 'Participant', thisParticipant, thisCondition, ...
                'BadChannelsRemovedCount', numel(rejectedChannelLabels));

            % --- Step 11c: RANSAC on a highpassed, Huber-CAR-referenced
            % decision copy
            EEGForRansacDecision = EEG;
            EEGForRansacDecision = pop_eegfiltnew(EEGForRansacDecision, ...
                'locutoff', ransacDecisionHighpassHz, 'minphase', 0);
            EEGForRansacDecision = pop_reref(EEGForRansacDecision, [], ...
                'refloc', czReflocStruct, 'huber', ransacHuberThresholdUV);

            origLabelsRansac = {EEGForRansacDecision.chanlocs.labels};
            EEGForRansacDecision = clean_artifacts(EEGForRansacDecision, ...
                'FlatlineCriterion',          'off', ...
                'Highpass',                   'off', ...
                'ChannelCriterion',           corrThreshold, ...
                'ChannelCriterionMaxBadTime', maxBrokenTimeFraction, ...
                'LineNoiseCriterion',         'off', ...
                'BurstCriterion',             'off', ...
                'WindowCriterion',            'off');
            newLabelsRansac = {EEGForRansacDecision.chanlocs.labels};
            rejectedRansacLabels = setdiff(origLabelsRansac, newLabelsRansac, 'stable');
            clear EEGForRansacDecision;

            % Apply decision to the REAL hpCutoffHz-filtered pipeline data 
            rejectRansacIdx = find(ismember({EEG.chanlocs.labels}, rejectedRansacLabels));
            if ~isempty(rejectRansacIdx)
                EEG = pop_select(EEG, 'nochannel', rejectRansacIdx);
            end

            logMsg(logFilePath, sprintf('%s/%s: RANSAC removed %d channel(s) [%s].', ...
                thisParticipant, thisCondition, numel(rejectedRansacLabels), ...
                strjoin(rejectedRansacLabels, ', ')));
            appendTrackingRow(trackingFilePath, 'Participant', thisParticipant, thisCondition, ...
                'BadChannelsRemoved_RANSAC', strjoin(rejectedRansacLabels, ';'));

            czWasRansacRejected = ismember(czReflocStruct.labels, rejectedRansacLabels);
            if czWasRansacRejected
                czRansacFateStr = 'REJECTED by RANSAC';
            else
                czRansacFateStr = 'kept (not rejected) by RANSAC';
            end
            logMsg(logFilePath, sprintf('%s/%s: reconstructed Cz in RANSAC decision copy was %s.', ...
                thisParticipant, thisCondition, czRansacFateStr));

            % Consolidated one-line summary across all three rejection
            % methods, printed directly to the console.
            % This is separate from EEGLAB's own per-channel diagnostic
            ransacLabelsForSummary = setdiff(rejectedRansacLabels, {czReflocStruct.labels}, 'stable');

            logMsg(logFilePath, sprintf('%s/%s: bad channels by method | flatline: %s | kurtosis: %s | RANSAC: %s', ...
                thisParticipant, thisCondition, ...
                strjoin(rejectedFlatlineLabels, ', '), ...
                strjoin(rejectedChannelLabels, ', '), ...
                strjoin(ransacLabelsForSummary, ', ')));

            % --- Step 12: ICA + automatic artifact component rejection
            icaChanind = 1:EEG.nbchan;

            rng(icaSeed);
            EEG = pop_runica(EEG, 'icatype', 'runica', 'extended', 1, ...
                'chanind', icaChanind, 'interrupt', 'off', 'maxsteps', icaMaxSteps);
            EEG = pop_iclabel(EEG, 'default');

            % ICLabel category order: Brain, Muscle, Eye, Heart,
            % Line Noise, Channel Noise, Other
            icaRejectThresholds = [ ...
                NaN                 NaN;   % Brain          (not screened)
                icaMuscleThreshold  1;     % Muscle
                icaEyeThreshold     1;     % Eye
                icaHeartThreshold   1;     % Heart
                NaN                 NaN;   % Line Noise     (not screened)
                NaN                 NaN;   % Channel Noise  (not screened)
                NaN                 NaN];  % Other          (not screened)

            EEG = pop_icflag(EEG, icaRejectThresholds);
            rejectedComponents = find(EEG.reject.gcompreject);

            if ~isempty(rejectedComponents)
                EEG = pop_subcomp(EEG, rejectedComponents, 0);
            end
            EEG = eeg_checkset(EEG);

            logMsg(logFilePath, sprintf('%s/%s: rejected %d ICA component(s) [%s].', ...
                thisParticipant, thisCondition, numel(rejectedComponents), ...
                mat2str(rejectedComponents)));
            appendTrackingRow(trackingFilePath, 'Participant', thisParticipant, thisCondition, ...
                'ICAComponentsRejectedCount', numel(rejectedComponents));
            appendTrackingRow(trackingFilePath, 'Participant', thisParticipant, thisCondition, ...
                'ICAComponentsRejectedIndices', mat2str(rejectedComponents));

            % --- Step 13: re-reference to common average, reconstruct Cz
            EEG = pop_reref(EEG, [], 'refloc', czReflocStruct);
            EEG = eeg_checkset(EEG);

            % --- Save output: split back into per-recording files ---
            if endSamples(end) ~= EEG.pnts
                logMsg(logFilePath, sprintf(['ERROR %s/%s: tracked recording boundaries sum to %d samples ' ...
                    'but the final array has %d. Something changed the time dimension between ' ...
                    'concatenation and saving; skipping split-save to avoid writing misaligned output.'], ...
                    thisParticipant, thisCondition, endSamples(end), EEG.pnts));
                appendTrackingRow(trackingFilePath, 'Participant', thisParticipant, thisCondition, ...
                    'ProcessingStatus', 'Failed: boundary/sample-count mismatch at save');
            else
                for r = 1:numel(recordingBoundaryLabels)
                    splitStartSec = (startSamples(r) - 1) / EEG.srate;
                    splitEndSec   = (endSamples(r)   - 1) / EEG.srate;

                    EEGsplit = pop_select(EEG, 'time', [splitStartSec, splitEndSec]);
                    EEGsplit = eeg_checkset(EEGsplit);

                    sampleDiff = abs(EEGsplit.pnts - recordingSampleCounts(r));
                    if sampleDiff > 2
                        logMsg(logFilePath, sprintf(['WARNING %s: split "%s" has %d samples, tracked ' ...
                            'count was %d (diff %d). Small (~1 sample) differences from pop_select ' ...
                            'rounding are normal; this is larger than that, worth checking.'], ...
                            thisParticipant, recordingBoundaryLabels{r}, EEGsplit.pnts, ...
                            recordingSampleCounts(r), sampleDiff));
                    end

                    splitFileName = sprintf('%s_preprocessed.set', recordingBoundaryLabels{r});
                    EEGsplit = pop_saveset(EEGsplit, 'filename', splitFileName, 'filepath', outputFolder);

                    logMsg(logFilePath, sprintf('%s/%s: saved split "%s" to %s (%d channels, %.1fs).', ...
                        thisParticipant, thisCondition, recordingBoundaryLabels{r}, ...
                        fullfile(outputFolder, splitFileName), EEGsplit.nbchan, EEGsplit.pnts / EEGsplit.srate));
                    appendTrackingRow(trackingFilePath, 'Recording', thisParticipant, thisCondition, ...
                        sprintf('SplitSaved_%s', recordingBoundaryLabels{r}), splitFileName);
                    appendTrackingRow(trackingFilePath, 'Recording', thisParticipant, thisCondition, ...
                        sprintf('FinalChannelCount_%s', recordingBoundaryLabels{r}), EEGsplit.nbchan);
                    appendTrackingRow(trackingFilePath, 'Recording', thisParticipant, thisCondition, ...
                        sprintf('FinalDurationSec_%s', recordingBoundaryLabels{r}), ...
                        sprintf('%.1f', EEGsplit.pnts / EEGsplit.srate));
                end

                appendTrackingRow(trackingFilePath, 'Participant', thisParticipant, thisCondition, ...
                    'ProcessingStatus', 'Complete');
                appendTrackingRow(trackingFilePath, 'Participant', thisParticipant, thisCondition, ...
                    'NumSplitFilesSaved', numel(recordingBoundaryLabels));
            end

        catch ME
            logMsg(logFilePath, sprintf('ERROR processing %s/%s: %s', ...
                thisParticipant, thisCondition, ME.message));
            appendTrackingRow(trackingFilePath, 'Participant', thisParticipant, thisCondition, ...
                'ProcessingStatus', sprintf('Failed: %s', ME.message));
        end

end

logMsg(logFilePath, 'Pipeline complete.');
diary off;
end


%% ========================================================================
%  LOCAL FUNCTIONS
% ========================================================================

function logMsg(logFilePath, msg)
% Print a timestamped message to the console and append it to the log file.
    timestamp = char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss'));
    fullMsg = sprintf('[%s] %s', timestamp, msg);
    fprintf('%s\n', fullMsg);
    fid = fopen(logFilePath, 'a');
    if fid ~= -1
        fprintf(fid, '%s\n', fullMsg);
        fclose(fid);
    end
end

function appendTrackingRow(trackingFilePath, level, participantID, condition, field, value)
% Append one row to the long-format tracking CSV:
% Timestamp, Level, ParticipantID, Condition, Field, Value
    timestamp = char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss'));
    if ~ischar(value) && ~isstring(value)
        value = num2str(value);
    end
    value = char(value);
    value = strrep(value, '"', '""');
    if any(value == ',') || any(value == '"')
        value = ['"' value '"'];
    end
    fid = fopen(trackingFilePath, 'a');
    if fid ~= -1
        fprintf(fid, '%s,%s,%s,%s,%s,%s\n', timestamp, level, participantID, condition, field, value);
        fclose(fid);
    end
end

function completedSet = findCompletedParticipants(outputFolder)
% Scans every tracking_summary_*.csv already present in outputFolder
    completedSet = containers.Map('KeyType', 'char', 'ValueType', 'logical');

    trackingFiles = dir(fullfile(outputFolder, 'tracking_summary_*.csv'));
    for i = 1:numel(trackingFiles)
        filePath = fullfile(trackingFiles(i).folder, trackingFiles(i).name);
        try
            rawText = fileread(filePath);
        catch
            continue;   % unreadable file: skip it
        end
        fileLines = strsplit(rawText, {char([13 10]), char(10)});
        for lineIdx = 2:numel(fileLines)   % row 1 is always the header
            thisLine = fileLines{lineIdx};
            if isempty(strtrim(thisLine))
                continue;
            end
            parts = strsplit(thisLine, ',');
            if numel(parts) < 6
                continue;   % malformed/truncated row (e.g. a crash mid-write): skip
            end
            if strcmp(parts{2}, 'Participant') && strcmp(parts{5}, 'ProcessingStatus') && strcmp(parts{6}, 'Complete')
                key = [parts{3} '|' parts{4}];
                completedSet(key) = true;
            end
        end
    end
end

function [condition, participantID] = parseFileInfo(fileName)
% Extract participant number
    condition = '';
    participantID = '';

    condMatch = regexpi(fileName, '(?<![A-Za-z])(EO|EC)(?![A-Za-z])', 'match', 'once');
    if ~isempty(condMatch)
        condition = upper(condMatch);
    end

    idMatch = regexpi(fileName, 'PAM_?\d+[A-Za-z]?', 'match', 'once');
    if ~isempty(idMatch)
        participantID = strrep(idMatch, '_', '');
    end
end

function EEG = loadEEGFile(filePath)
% Load a single BrainVision recording (.vhdr)
    filePath = char(filePath);
    [fPath, fName, ext] = fileparts(filePath);
    switch lower(ext)
        case '.vhdr'
            if isempty(which('pop_loadbv'))
                error(['pop_loadbv not found. Install the "bva-io" plugin via the ' ...
                       'EEGLAB Plugin Manager to load BrainVision files.']);
            end
            EEG = pop_loadbv(fPath, [fName ext]);
        otherwise
            error('Unsupported file extension "%s". This script expects .vhdr input.', ext);
    end
    EEG = eeg_checkset(EEG);
end

function EEG = dftLineNoiseRemoval(EEG, dftFreqs)
% DFT-style line-noise removal
    fs = EEG.srate;
    nSamples = EEG.pnts;
    t = (0:nSamples-1)' / fs;

    nFreqs = numel(dftFreqs);
    H = ones(nSamples, 2 * nFreqs + 1);  % last column: local-mean term
    for k = 1:nFreqs
        H(:, 2*k - 1) = cos(2 * pi * dftFreqs(k) * t);
        H(:, 2*k)     = sin(2 * pi * dftFreqs(k) * t);
    end

    coeffs = H \ double(EEG.data)';  % (2*nFreqs+1) x nChan

    lineEstimate = zeros(nSamples, EEG.nbchan);
    for k = 1:nFreqs
        lineEstimate = lineEstimate + coeffs(2*k - 1, :) .* H(:, 2*k - 1) ...
                                     + coeffs(2*k, :)     .* H(:, 2*k);
    end

    EEG.data = double(EEG.data) - lineEstimate';
    EEG = eeg_checkset(EEG);
end

function [EEG, filtInfo] = filterEEGZeroPhaseIIR(EEG, cutoffHz, filterType, order, padMultiplier, taperFrac)
%
% Inputs:
%   cutoffHz      - filter cutoff (Hz)
%   filterType    - 'high' or 'low' (passed straight to butter())
%   order         - Butterworth order, pre-filtfilt-style doubling
%   padMultiplier - pad length = this x the measured step-response
%                   settling length
%   taperFrac     - outer fraction of each pad that is cosine-tapered to
%                   zero (0 = no taper, plain mirror throughout)
%
% Output filtInfo fields: b, a (filter coefficients), order, cutoffHz,
% padSamplesRequested (before any clipping), padSamples (after clipping
% to fit inside the recording), padClipped (true if clipping occurred,
% meaning the recording was too short for the full calibrated pad),
% settlingSearchExhausted (true if even the 600s search ceiling below
% wasn't enough to find genuine settling, meaning basePad itself, and
% therefore the pad, is an UNDERESTIMATE, not just clipped afterward).
    fs = EEG.srate;
    Wn = cutoffHz / (fs / 2);
    [b, a] = butter(order, Wn, filterType);

    dcGain = sum(b) / sum(a);
    horizonSec = 5;
    ceilingSec = 600;
    settlingSearchExhausted = false;
    while true
        searchN = max(round(horizonSec * fs), 2);
        stepResponse = filter(b, a, ones(1, searchN));
        totalSwing = abs(dcGain - stepResponse(1));
        if totalSwing == 0
            basePad = round(1 * fs);   % degenerate filter (shouldn't happen); fall back to 1s
            break;
        end
        aboveThresh = find(abs(stepResponse - dcGain) > 1e-3 * totalSwing, 1, 'last');
        if isempty(aboveThresh)
            basePad = 1;
            break;
        end
        if aboveThresh < searchN || horizonSec >= ceilingSec
            basePad = aboveThresh;
            settlingSearchExhausted = (aboveThresh >= searchN) && (horizonSec >= ceilingSec);
            break;
        end
        horizonSec = horizonSec * 2;   
    end

    padSamplesRequested = round(padMultiplier * basePad);
    padSamples = min(padSamplesRequested, EEG.pnts - 1);
    padSamples = max(padSamples, 0);

    x = double(EEG.data);
    xPadded = taperedMirrorPad(x, padSamples, taperFrac);

    y = filter(b, a, xPadded, [], 2);
    y = fliplr(y);
    y = filter(b, a, y, [], 2);
    y = fliplr(y);

    EEG.data = y(:, padSamples + 1 : padSamples + EEG.pnts);
    EEG = eeg_checkset(EEG);

    filtInfo.b = b;
    filtInfo.a = a;
    filtInfo.order = order;
    filtInfo.cutoffHz = cutoffHz;
    filtInfo.padSamplesRequested = padSamplesRequested;
    filtInfo.padSamples = padSamples;
    filtInfo.padClipped = padSamples < padSamplesRequested;
    filtInfo.settlingSearchExhausted = settlingSearchExhausted;
end

function xPadded = taperedMirrorPad(x, padSamples, taperFrac)
% Mirror-reflect padSamples on each side of x (nChan x nSamples, padding
% along dim 2), then cosine-taper the OUTER taperFrac fraction of each pad.
    if padSamples == 0
        xPadded = x;
        return;
    end

    preMirror  = fliplr(x(:, 1:padSamples));              % last column = x(:,1), continuous at the seam
    postMirror = fliplr(x(:, end-padSamples+1:end));       % first column = x(:,end), continuous at the seam

    taperLen = max(1, round(taperFrac * padSamples));
    taperLen = min(taperLen, padSamples);
    ramp = (1 - cos(linspace(0, pi, taperLen))) / 2;       % 0 -> 1

    preWin = ones(1, padSamples);
    preWin(1:taperLen) = ramp;                             % 0 at the far end, 1 at the seam
    preMirror = preMirror .* preWin;

    postWin = ones(1, padSamples);
    postWin(end-taperLen+1:end) = fliplr(ramp);            % 1 at the seam, 0 at the far end
    postMirror = postMirror .* postWin;

    xPadded = [preMirror, x, postMirror];
end

function [EEG, trimInfo] = trimEdgeBursts(EEG, windowSec, sdThreshold, maxTrimSec)
% Adaptive progressive edge trim: scans EVERY window within maxTrimSec of
% each edge on EEG.data (filtered data, this runs after Step 7 lowpass),
% trimming through the FURTHEST-IN window whose median cross-channel
% variance exceeds sdThreshold x the recording's baseline median window
% variance. 
%
% NOTE: detection runs on already-filtered data
    fs = EEG.srate;
    win_samples = round(windowSec * fs);
    max_trim_samples = round(maxTrimSec * fs);

    % 1. Baseline median variance across the whole recording
    win_starts = 1:win_samples:EEG.pnts-win_samples;
    all_var = arrayfun(@(i) median(var(EEG.data(:, i:i+win_samples-1), 0, 2)), win_starts);
    baseline_var = median(all_var);

    % 2. Adaptive search: beginning edge
    start_sample = 1;
    for i = 1:win_samples:(max_trim_samples - win_samples + 1)
        win_data = EEG.data(:, i:i+win_samples-1);
        win_var = median(var(win_data, 0, 2));
        if win_var > (baseline_var * sdThreshold)
            start_sample = i + win_samples;
        end
    end

    % 3. Adaptive search: ending edge
    end_sample = EEG.pnts;
    for i = (EEG.pnts - win_samples + 1):-win_samples:(EEG.pnts - max_trim_samples + 1)
        win_data = EEG.data(:, i:i+win_samples-1);
        win_var = median(var(win_data, 0, 2));
        if win_var > (baseline_var * sdThreshold)
            end_sample = i - 1;
        end
    end

    trimInfo.trimStart       = start_sample > 1;
    trimInfo.trimEnd         = end_sample < EEG.pnts;
    trimInfo.startTrimmedSec = (start_sample - 1) / fs;
    trimInfo.endTrimmedSec   = (EEG.pnts - end_sample) / fs;

    if ~trimInfo.trimStart && ~trimInfo.trimEnd
        return;
    end

    % 4. Apply the trim
    start_sec = (start_sample - 1) / fs;
    end_sec   = (end_sample - 1) / fs;
    EEG = pop_select(EEG, 'time', [start_sec, end_sec]);
end


function [isBadRecording, badRecInfo] = detectBadRecording(EEG, windowSec, highVarThreshold, ...
    lowVarThreshold, channelFracThreshold, minBadDurationSec)
% Flags a recording as unusable if a large FRACTION of channels show
% simultaneous, sustained amplitude failure (massive artifact and/or
% flat/near-dead) ANYWHERE in the recording, not just near the true
% edges the way trimEdgeBursts checks.

    fs          = EEG.srate;
    win_samples = round(windowSec * fs);
    nWindows    = floor(EEG.pnts / win_samples);

    badRecInfo = struct('fracBad', 0, 'startSec', NaN, 'endSec', NaN);
    if nWindows < 1
        % Recording shorter than one window: nothing to scan, defer to
        % the duration check that already ran before this function.
        isBadRecording = false;
        return;
    end

    nChans = EEG.nbchan;

    % Per-channel, per-window variance
    winVar = zeros(nChans, nWindows);
    for w = 1:nWindows
        idxStart = (w - 1) * win_samples + 1;
        idxEnd   = w * win_samples;
        winVar(:, w) = var(EEG.data(:, idxStart:idxEnd), 0, 2);
    end

    % Per-channel baseline: this channel's own median variance across
    % the whole recording
    chanBaseline = median(winVar, 2);   % nChans x 1

    isHighBad = winVar > (chanBaseline * highVarThreshold);
    isLowBad  = winVar < (chanBaseline * lowVarThreshold);
    isBadWin  = isHighBad | isLowBad;   % nChans x nWindows logical

    fracBadChannels = mean(isBadWin, 1);   % 1 x nWindows
    overThreshold   = fracBadChannels > channelFracThreshold;
    minBadWindows   = ceil(minBadDurationSec / windowSec);

    isBadRecording = false;
    if any(overThreshold)
        % Longest run of consecutive over-threshold windows
        d         = diff([0, overThreshold, 0]);
        runStarts = find(d == 1);
        runEnds   = find(d == -1) - 1;
        runLengths = runEnds - runStarts + 1;
        [maxLen, idx] = max(runLengths);
        if maxLen >= minBadWindows
            isBadRecording = true;
            badRecInfo.startSec = (runStarts(idx) - 1) * windowSec;
            badRecInfo.endSec   = runEnds(idx) * windowSec;
            badRecInfo.fracBad  = max(fracBadChannels(runStarts(idx):runEnds(idx)));
        end
    end
end