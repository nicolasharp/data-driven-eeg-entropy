% calcShannonEntropy_BrainVision_pure_cluster

% Used to: loop through EEGLAB .set files (one per participant/recording,
% ALL surviving channels inside each file) produced by the current
% BrainVision/EEGLAB preprocessing pipeline, compute per-channel Shannon
% entropy
%
% Export long-format CSVs: subjectID | Condition | Recording |
% Channel | Entropy | ...
%
% ---------------------------------------------------------------------------
% WHAT THE ENTROPY MEASURE IS
% ---------------------------------------------------------------------------
% ENERGY-BASED Shannon entropy, not a histogram (amplitude-distribution) entropy
%     P(t) = x(t)^2 / sum(x.^2)          share of the signal's energy in sample t
%     H    = -sum( P .* log2(P) )        in bits
% It measures how evenly the signal's energy is spread over time. Bursts,
% artifacts and slow amplitude modulation concentrate energy in fewer samples
% and lower H.
% ---------------------------------------------------------------------------
% ANALYSIS AND OUTPUT FILES
% ---------------------------------------------------------------------------
% One estimate per channel, over the whole recording
%   <export_prefix>_whole-pure_<date>.csv       entropy of the preprocessed signal as is
%   <export_prefix>_failed_files_<date>.txt     only if some files failed: name and error
%   excluded/<same name as the CSV>             rows of the recordings in exclusionFile
%                                               (entropy computed, but kept out of the main CSV)
%   <date> is the day the job started (yyyy-mm-dd), so runs on different days do not
%   overwrite each other. export_prefix is set by hand in the configuration.
%
% Columns (find_eeg_regions_stability.py reads the first five and ignores the rest):
%   subjectID, Condition, Recording, Channel
%   Entropy             H in bits over the whole recording
%   NSamples            samples behind H (the recording length). H depends on it, so
%                       it can be used as a covariate.
%   Log10SD_rawSignal   log10 of the channel's SD (uV). H does not use amplitude, so
%                       use this to check whether entropy and amplitude are
%                       nonetheless related, and as a possible covariate.
%
%   Uses: EEGLAB (pop_loadset)

clear; clc;

%% ================= USER CONFIGURATION (SET MANUALLY) =================
% Fill in the paths below before running. Linux-style paths (forward slashes,
% case sensitive).
%   folderPath and export_folderPath are required.
%   toolboxPath, eeglabPath and jShannonDir are optional: leave '' if EEGLAB (and,
%   for the one-file check, jShannonEntropy) are already on the MATLAB path.
toolboxPath       = '';   % optional: toolbox root, added with genpath (e.g. where EEGLAB lives)
eeglabPath        = '';   % optional: EEGLAB root folder, only if it is NOT under toolboxPath
jShannonDir       = '';   % optional: folder with jShannonEntropy.m (only used for the check)
folderPath        = '';   % REQUIRED: folder with the .set files
export_folderPath = '';   % REQUIRED: the CSV is written here (created if missing)
% File name stem, set by hand. '_whole-pure' and the date the job runs
% (yyyy-mm-dd) are appended automatically. '' = names start with 'whole-pure'.
export_prefix     = '';

% Recordings excluded from analysis (e.g. failed visual inspection). Entropy is still computed for
% them, but their rows go to an 'excluded' subfolder of export_folderPath (same file name) instead
% of the main CSV. The file needs columns subjectID, Condition, Recording; any other column (e.g.
% reason) is ignored. IDs match with or without 'PAM' and underscores (PAM371 = PAM_371 = 371).
% A relative path is taken from the folder MATLAB runs in (the scripts folder, via the sbatch file).
% '' = exclude nothing.
exclusionFile = '';   % no exclusions: every recording goes into the main CSV

% Check the local entropy function against jShannonEntropy on the first file processed.
verifyAgainstJShannon = true;

% true: after writing the output for the files that worked, end with an error
% if any file failed, so the job exits non-zero and SLURM marks it FAILED.
% false: failures are listed (stderr and _failed_files.txt) but the job succeeds.
errorIfAnyFileFailed = false;
%% ========================================================================

%% PATH SETUP AND SANITY CHECKS
if ~isempty(toolboxPath)
    if ~isfolder(toolboxPath)
        error('toolboxPath does not exist: %s', toolboxPath);
    end
    addpath(genpath(toolboxPath));
end
if ~isempty(eeglabPath)
    if ~isfolder(eeglabPath)
        error('eeglabPath does not exist: %s', eeglabPath);
    end
    addpath(eeglabPath);
end
if ~isempty(jShannonDir)
    if endsWith(jShannonDir, '.m')
        jShannonDir = fileparts(jShannonDir);        % accept the path to the file itself
    end
    if isfolder(jShannonDir)
        addpath(jShannonDir);
    end
end

if isempty(folderPath)
    error('folderPath is not set: fill in the folder with the .set files in the configuration.');
end
if isempty(export_folderPath)
    error('export_folderPath is not set: fill in the output folder in the configuration.');
end
if isempty(which('eeglab'))
    error('EEGLAB not found on the MATLAB path. Check toolboxPath (%s) or set eeglabPath.', toolboxPath);
end
if verifyAgainstJShannon && isempty(which('jShannonEntropy'))
    warning(['jShannonEntropy not found (jShannonDir = %s). The check against it will be skipped; ', ...
             'it is not needed to compute entropy.'], jShannonDir);
end
if ~isfolder(folderPath)
    error('Input folder does not exist: %s', folderPath);
end
if ~isfolder(export_folderPath)
    mkdir(export_folderPath);
end
runDate = char(datetime('now', 'Format', 'yyyy-MM-dd'));   % date the job starts, appended to every output name
if isempty(export_prefix)
    stem = '';
else
    stem = [export_prefix '_'];
end
outName  = sprintf('%swhole-pure_%s.csv', stem, runDate);
failName = sprintf('%sfailed_files_%s.txt', stem, runDate);

% Exclusion list: read now, so a wrong path stops the job before any file is processed.
excludedKeys = strings(0, 1);
if ~isempty(exclusionFile)
    if ~isfile(exclusionFile)
        error('exclusionFile not found: %s (set exclusionFile = '''' to exclude nothing).', exclusionFile);
    end
    exTab = readtable(exclusionFile, 'TextType', 'string', 'Delimiter', ',');
    if ~all(ismember({'subjectID', 'Condition', 'Recording'}, exTab.Properties.VariableNames))
        error('exclusionFile needs columns subjectID, Condition and Recording: %s', exclusionFile);
    end
    excludedKeys = recordingKey(exTab.subjectID, exTab.Condition, exTab.Recording);
end
excludedDir = fullfile(export_folderPath, 'excluded');
if ~isempty(excludedKeys) && ~isfolder(excludedDir)
    mkdir(excludedDir);
end
if exist(fullfile(export_folderPath, outName), 'file')
    warning('Output %s already exists in %s and will be overwritten.', outName, export_folderPath);
end

eeglab('nogui');   % no GUI, safe on a headless node

% Settings echoed into the SLURM log, so every output can be traced to its run.
jobID = getenv('SLURM_JOB_ID');
if isempty(jobID)
    jobID = '(not a SLURM job)';
end
fprintf('\n=== calcShannonEntropy_BrainVision_pure_cluster ===\n');
fprintf('  SLURM job:      %s\n', jobID);
fprintf('  Input folder:   %s\n', folderPath);
fprintf('  Output folder:  %s\n', export_folderPath);
if isempty(exclusionFile)
    fprintf('  Exclusions:     none\n');
else
    fprintf('  Exclusions:     %d recording(s) listed in %s; their rows go to %s\n', ...
        numel(excludedKeys), exclusionFile, excludedDir);
end
fprintf('  Output name:    %s\n\n', outName);

%% ONE FILE ONLY (inert example for interactive testing, not part of the run)
% EEG = pop_loadset('filename', 'PAM224_EO2_preprocessed.set', 'filepath', folderPath);
% x = double(EEG.data(1, :));                % one channel's time series
% H = energyShannonEntropy(x(isfinite(x)))

%% MAIN LOOP (one table chunk per file, concatenated at the end)
fileList = dir(fullfile(folderPath, '*.set'));
[~, order] = sort({fileList.name});                  % deterministic order
fileList = fileList(order);
nFiles = numel(fileList);
fprintf('Found %d .set files in %s\n', nFiles, folderPath);
if nFiles == 0
    error('No .set files found in %s', folderPath);
end

chunks = cell(nFiles, 1);
failed = {};
verified = false;
tStart = tic;

for i = 1:nFiles
    filename = fileList(i).name;
    fprintf('Processing file %d of %d: %s\n', i, nFiles, filename);

    try
        % pop_loadset, not raw load(): handles data stored inline in the .set or
        % in a companion .fdt file.
        EEG = pop_loadset('filename', filename, 'filepath', folderPath);
        if EEG.trials > 1
            error('%s is epoched (%d trials). This script expects continuous data.', filename, EEG.trials);
        end

        [subjectID, condition, recording] = extractInfoFromFilename(filename);

        % Channel identity comes from EEG.chanlocs(ch).labels, NOT the loop index:
        % bad-channel rejection means different recordings keep different SUBSETS
        % of channels, so the same index can be a different physical channel.
        nCh    = EEG.nbchan;
        labels = string({EEG.chanlocs.labels})';
        data   = double(EEG.data);                       % channels x samples
        sdRaw  = std(data, 0, 2, 'omitnan');
        log10sd = log10(sdRaw);
        log10sd(~isfinite(log10sd)) = NaN;

        % One-file check that the local function reproduces jShannonEntropy.
        if verifyAgainstJShannon && ~verified
            if exist('jShannonEntropy', 'file')
                d = NaN(nCh, 1);
                for ch = 1:nCh
                    d(ch) = abs(jShannonEntropy(double(EEG.data(ch, :))) - energyShannonEntropy(data(ch, :)));
                end
                if any(isnan(d))
                    fprintf(['  Check: jShannonEntropy returned NaN for %d channel(s) of this file ', ...
                             '(a sample exactly equal to 0); the local function handles that.\n'], sum(isnan(d)));
                end
                fprintf('  Check against jShannonEntropy: max abs difference %.3g bits over %d channels.\n', ...
                    max(d, [], 'omitnan'), sum(~isnan(d)));
            else
                fprintf('  Check skipped: jShannonEntropy is not on the MATLAB path.\n');
            end
            verified = true;
        end

        % Entropy of the preprocessed signal as is, over the whole recording.
        % Missing (NaN/Inf) samples, if any, are left out.
        H        = NaN(nCh, 1);
        nSamples = zeros(nCh, 1);
        for ch = 1:nCh
            x = data(ch, :);
            x = x(isfinite(x));
            nSamples(ch) = numel(x);
            if ~isempty(x)
                H(ch) = energyShannonEntropy(x);
            end
        end

        chunks{i} = table(repmat(string(subjectID), nCh, 1), repmat(string(condition), nCh, 1), ...
                          repmat(recording, nCh, 1), labels, H, nSamples, log10sd, ...
            'VariableNames', {'subjectID', 'Condition', 'Recording', 'Channel', 'Entropy', ...
                              'NSamples', 'Log10SD_rawSignal'});
    catch ME
        % One bad file should not kill the whole job.
        fprintf(2, 'FAILED on %s: %s\n', filename, ME.message);
        failed{end+1, 1} = sprintf('%s\t%s', filename, ME.message); %#ok<SAGROW>
        chunks{i} = [];                              % drop any partial results of this file
    end
end

%% EXPORT
if all(cellfun(@isempty, chunks))
    error('No files were processed successfully.');
end
resultsTable = vertcat(chunks{~cellfun(@isempty, chunks)});

% Excluded recordings: their rows go to the 'excluded' subfolder, the rest to the main CSV.
if ~isempty(excludedKeys)
    rowKeys = recordingKey(resultsTable.subjectID, resultsTable.Condition, resultsTable.Recording);
    isExcl = ismember(rowKeys, excludedKeys);
    found = unique(rowKeys(isExcl));
    fprintf('\nExcluded %d of %d listed recording(s) (%d rows):\n', numel(found), numel(unique(excludedKeys)), sum(isExcl));
    fprintf('  %s\n', found{:});
    notFound = setdiff(unique(excludedKeys), found);
    if ~isempty(notFound)
        warning(['%d recording(s) in %s match no processed file (check the IDs, or the file ', ...
                 'failed): %s'], numel(notFound), exclusionFile, strjoin(notFound, ', '));
    end
    exFile = fullfile(excludedDir, outName);
    writetable(resultsTable(isExcl, :), exFile);
    fprintf('Wrote %s (%d rows, excluded recordings).\n', exFile, sum(isExcl));
    resultsTable = resultsTable(~isExcl, :);
end

outFile = fullfile(export_folderPath, outName);
writetable(resultsTable, outFile);
fprintf('\nWrote %s (%d rows). First rows:\n', outFile, height(resultsTable));
disp(resultsTable(1:min(5, height(resultsTable)), :));

%% FAILURES AND SUMMARY
fprintf('\nProcessed %d of %d file(s) in %.1f min.\n', nFiles - numel(failed), nFiles, toc(tStart) / 60);
if ~isempty(failed)
    failFile = fullfile(export_folderPath, failName);
    fid = fopen(failFile, 'w');
    fprintf(fid, '%s\n', failed{:});
    fclose(fid);
    fprintf(2, '%d file(s) failed (listed in %s):\n', numel(failed), failFile);
    fprintf(2, '  %s\n', failed{:});
    if errorIfAnyFileFailed
        error('%d file(s) failed; output for the others was written.', numel(failed));
    end
end

%% ---------- Local functions ----------
function k = recordingKey(ids, conds, recs)
    ids = upper(strtrim(string(ids(:))));
    ids = regexprep(ids, '[_\s]', '');
    ids = regexprep(ids, '\.0$', '');
    ids = regexprep(ids, '^PAM', '');
    conds = upper(strtrim(string(conds(:))));
    conds(ismember(conds, ["1", "1.0", "EYES OPEN", "OPEN"])) = "EO";
    conds(ismember(conds, ["0", "0.0", "EYES CLOSED", "CLOSED"])) = "EC";
    recs = double(string(recs(:)));
    k = ids + "_" + conds + string(recs);
end

function H = energyShannonEntropy(x)
% Same formula as jShannonEntropy: P = x.^2 / sum(x.^2); H = -sum(P .* log2(P)).
% Differences: double precision, any vector orientation, and 0*log2(0) taken
% as 0 (jShannonEntropy returns NaN if any sample is exactly 0).
    x = double(x(:));
    E = x .^ 2;
    total = sum(E);
    if ~(total > 0) || ~isfinite(total)
        H = NaN;
        return
    end
    P = E(E > 0) / total;
    H = -sum(P .* log2(P));
end

function [subjectID, condition, recording] = extractInfoFromFilename(filename)
% Condition ("EO"/"EC") and Recording (the number, e.g. 1, 2, 3) are
% captured as separate groups, so they come out as separate table columns.
    [~, name, ~] = fileparts(filename);
    tokens = regexp(name, '^(.*)_(E[CO])(\d+)_preprocessed$', 'tokens');
    if isempty(tokens)
        error('Filename format not recognized: %s', name);
    end
    subjectID = strrep(tokens{1}{1}, '_', '');
    condition = tokens{1}{2};
    recording = str2double(tokens{1}{3});
end
