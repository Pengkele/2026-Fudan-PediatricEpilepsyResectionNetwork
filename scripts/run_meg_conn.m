%% MEG：事件密集片段、AAL2 网格、LCMV 和三种连接
% 在 Brainstorm 中加载本项目 brainstorm_db/FuDanEpilepsy 后运行此脚本。
% 每个有标记的连续记录独立选取 180 s，导入 36 个 5 s epoch。
% 已导入会话原位标坏；新数据另建 conn180_* 文件夹。默认接续已完成步骤。
% 依赖本机 X-MAG Brainstorm、FieldTrip 和 SPM12。

scriptDir = fileparts(mfilename('fullpath'));
projectDir = fileparts(scriptDir);
addpath(scriptDir);
bstDir = 'D:/Xmag/MEG_NeuroTool/MMAS/Brainstorm/brainstorm3';
protocolName = 'FuDanEpilepsy';
subjects = {};                       % 空=全部；例如 {'sub-0001','sub-0002'}
resume = true;                       % 改过事件/网格/通道参数后，设 false 重新计算
eventPattern = '(?i)^(ses\d+(_\d+)?|event_?\d+|spike_.+)$';
eventOverrides = cell(0, 2);          % {'sub-0001', '(?i)^ses001$'}
% 优先匹配同次采集；未匹配时使用同被试目录排序中首个 FieldTrip 通道。
% 可指定：{被试, 原始文件basename（无扩展名）, 已导入会话文件夹名}。
channelOverrides = cell(0, 3);
missingChannel = 'first';            % 复制同被试已有通道到新导入文件夹
bands = {'delta','2, 4','mean'; 'theta','5, 7','mean'; ...
         'alpha','8, 12','mean'; 'beta','15, 29','mean'; ...
         'gamma1','30, 59','mean'; 'gamma2','60, 80','mean'};
% AEC 截图未展开 Edit 频段设置，这里明确采用与 wPLI/ciPLV 相同的六频段。

addpath(bstDir);
if ~brainstorm('status'), brainstorm nogui; end
gui_brainstorm('SetCurrentProtocol', bst_get('Protocol', protocolName));
addpath(scriptDir, '-begin');         % 使用项目中保持公式不变的 bst_henv 优化副本
protocol = bst_get('ProtocolInfo');
derivativesDir = fullfile(projectDir, 'derivatives');
if isempty(subjects)
    folders = dir(fullfile(derivativesDir, 'sub-*'));
    subjects = {folders([folders.isdir]).name};
end
bst_report('Start', []);

% 先完成全部图谱，使独立 Python 的 MRI/PET 流程可以与 MEG 同时运行。
available = cellfun(@(s)isfile(fullfile(derivativesDir,s,'mri_bst.nii')) && ...
    isfile(fullfile(derivativesDir,s,'t1_slicer.nii')), subjects);
fprintf('缺少解剖输入的被试：%s\n', strjoin(subjects(~available), ', '));
subjects = subjects(available);
for iSubjectLoop = 1:numel(subjects)
    subject = subjects{iSubjectLoop};
    fprintf('\n图谱准备 %s\n', subject);
    [~, iSubject] = bst_get('Subject', subject);
    outDir = fullfile(derivativesDir, subject);
    if ~resume || ~isfile(fullfile(outDir, 'aal2_grid.mat'))
        meg_prepare_atlas(iSubject, outDir);
    end
    if ~resume || ~isfile(fullfile(outDir, 'aal2_slicer.nii'))
        meg_register_atlas(outDir);
    end
end
db_save(1);

for iSubjectLoop = 1:numel(subjects)
    subject = subjects{iSubjectLoop};
    fprintf('\n%s\n', subject);
    [~, iSubject] = bst_get('Subject', subject);
    outDir = fullfile(derivativesDir, subject);
    completed = {'meg_aec.mat', 'meg_pli.mat', 'meg_ciplv.mat'};
    if resume && all(cellfun(@(name)isfile(fullfile(outDir, 'conn', name)), completed))
        fprintf('  三种 MEG 连接已完成，跳过该被试。\n');
        continue;
    end
    grid = load(fullfile(outDir, 'aal2_grid.mat'));
    GridLoc = grid.GridLoc;
    labels = grid.labels;
    roi_ids = grid.roi_ids;
    atlasName = sprintf('Volume %d: AAL2', size(GridLoc, 1));
    pattern = eventPattern;
    override = find(strcmp(eventOverrides(:,1), subject), 1);
    if ~isempty(override), pattern = eventOverrides{override,2}; end
    subjectData = fullfile(protocol.STUDIES, subject);
    previousImports = dir(fullfile(subjectData, 'conn180_*'));
    if resume && ~isempty(previousImports)
        % 原生刷新该被试的会话索引，恢复中断前已写入磁盘的源链接。
        db_reload_conditions(iSubject);
    end
    channelSources = imported_channels(subjectData, ~(resume && ~isempty(previousImports)));
    rawLinks = dir(fullfile(subjectData, '@raw*', 'data_0raw*.mat'));
    sourceFiles = {};
    windows = struct('raw_file', {}, 'event_labels', {}, 'time_window', {}, ...
        'event_count', {}, 'channel_source', {}, 'n_imported', {}, 'n_good', {});
    skipped = {};

    for iRaw = 1:numel(rawLinks)
        rawFile = fullfile(rawLinks(iRaw).folder, rawLinks(iRaw).name);
        raw = in_bst_data(rawFile, 'F');
        events = raw.F.events;
        chosen = ~cellfun(@isempty, regexp({events.label}, pattern, 'once'));
        chosen = chosen & ~arrayfun(@(e)isempty(e.times), events);
        if ~any(chosen), continue; end
        selected = events(chosen);
        % 多名标记者复制的同一时刻只计一次；区间事件以起点计数。
        eventTimes = unique(cell2mat(arrayfun(@(e)e.times(1,:), selected, ...
            'UniformOutput', false)));
        if isempty(eventTimes), continue; end % 有事件类别，但尚无任何标记时刻
        % 不足 180 s 的记录不补零，保留完整 36 个 epoch 的分析定义。
        nSamples = diff(round(raw.F.prop.times * raw.F.prop.sfreq)) + 1;
        if nSamples < round(180 * raw.F.prop.sfreq)
            reason = sprintf('Recording duration %.3f s is shorter than 180 s', ...
                nSamples / raw.F.prop.sfreq);
            fprintf('  跳过短记录 %s：%s\n', rawLinks(iRaw).folder, reason);
            skipped(end+1,:) = {rawFile, reason}; %#ok<SAGROW>
            continue;
        end
        [timeWindow, nEvents] = dense_window(eventTimes, raw.F.prop, 180);
        [~, rawBase, rawExt] = fileparts(raw.F.filename);
        sourceIndex = find(strcmp({channelSources.raw_base}, rawBase), 1);
        % 同一次采集的预处理版本可有不同文件名后缀。
        acquisition = regexp(rawBase, '\d{14}', 'match', 'once');
        if isempty(sourceIndex) && ~isempty(acquisition)
            sourceIndex = find(strcmp({channelSources.acquisition}, acquisition), 1);
        end
        override = find(strcmp(channelOverrides(:,1), subject) & ...
            strcmp(channelOverrides(:,2), rawBase), 1);
        if ~isempty(override)
            sourceIndex = find(strcmp({channelSources.condition}, ...
                channelOverrides{override,3}), 1);
        end
        if isempty(sourceIndex) && strcmp(missingChannel, 'first')
            sourceIndex = 1;
        end
        if isempty(sourceIndex)
            fprintf('  跳过 %s：无对应 FieldTrip 通道，可在 channelOverrides 中指定。\n', rawBase);
            skipped(end+1,:) = {rawFile, 'No matching FieldTrip channel'}; %#ok<SAGROW>
            continue;
        end
        channelSource = channelSources(sourceIndex);
        fprintf('  %s：%.3f–%.3f s，%d 个标记，通道来自 %s\n', ...
            rawBase, timeWindow, nEvents, channelSource.condition);
        condition = sprintf('conn180_%02d_%s', iRaw, channelSource.condition);
        kernels = dir(fullfile(subjectData, condition, 'results_PNAI_MEG_KERNEL_*.mat'));
        if resume && ~isempty(kernels)
            % 直接恢复已登记的好试次源链接，不重复导入或重新估计空间滤波器。
            [~, iStudy] = bst_get('StudyWithCondition', fullfile(subject, condition));
            db_reload_studies(iStudy);
            study = bst_get('Study', iStudy);
            good = {study.Data(~[study.Data.BadTrial]).FileName};
            links = study.Result(logical([study.Result.isLink]));
            links = links(ismember({links.DataFile}, good));
            sourceFiles = [sourceFiles, {links.FileName}]; %#ok<AGROW>
            windows(end+1) = struct('raw_file', rawFile, ...
                'event_labels', {{selected.label}}, 'time_window', timeWindow, ...
                'event_count', nEvents, 'channel_source', channelSource.channel_file, ...
                'n_imported', numel(study.Data), 'n_good', numel(good)); %#ok<SAGROW>
            continue;
        end

        % 数据库迁移后部分 header 仍指向旧盘符；只在内存中改成同目录 .bst。
        raw.F.filename = fullfile(rawLinks(iRaw).folder, [rawBase rawExt]);
        originalChannel = in_bst_channel(bst_get('ChannelFileForStudy', rawFile));
        [~, condition] = fileparts(file_unique(fullfile(subjectData, condition)));
        iStudy = db_add_condition(subject, condition, 1);
        options = db_template('ImportOptions');
        options.ImportMode = 'Time';
        options.TimeRange = timeWindow;
        options.SplitRaw = 1;
        options.SplitLength = 5;
        options.Resample = 1;
        options.ResampleFreq = 500;
        options.UseSsp = 1;
        options.RemoveBaseline = 'all';   % 每个输出文件的所有时间点计算基线
        options.BaselineSensorType = ''; % All recordings
        options.CreateConditions = 1;
        options.ChannelReplace = 2;
        options.ChannelAlign = 0;
        options.IgnoreShortEpochs = 2;
        options.EventsMode = 'ignore';
        options.EventsTrackMode = 'value';
        options.DisplayMessages = 0;
        epochs = import_data(raw.F, originalChannel, raw.F.format, ...
            iStudy, iSubject, options);
        [~, iStudy] = bst_get('DataFile', epochs{1});
        % 相对时间统一到 0--4.998 s，供跨 epoch 去诱发平均和协方差计算。
        % 原始时间段保留在 History/import_time 和 meg_windows.mat 中。
        for iEpoch = 1:numel(epochs)
            data = in_bst_data(epochs{iEpoch});
            offset = data.Time(1);
            data.Time = (0:numel(data.Time)-1) / 500;
            for iEvent = 1:numel(data.Events)
                data.Events(iEvent).times = data.Events(iEvent).times - offset;
            end
            data = bst_history('add', data, 'time', sprintf('Epoch origin: %.6f s', offset));
            bst_save(file_fullpath(epochs{iEpoch}), data, 'v6');
        end

        % 导入时已应用 SSP；复制几何信息后保留新导入文件的投影器状态。
        importedChannel = in_bst_channel(bst_get('ChannelFileForStudy', epochs{1}));
        channel = in_bst_channel(channelSource.channel_file);
        [~, channelOrder] = ismember({importedChannel.Channel.Name}, {channel.Channel.Name});
        channel.Channel = channel.Channel(channelOrder);
        channel.Projector = importedChannel.Projector;
        ref = strcmpi({channel.Channel.Type}, 'MEG REF');
        [channel.Channel(ref).Type] = deal('STIM');
        db_set_channel(iStudy, channel, 2, 0);

        % X-MAG 原生 3σ：std(epoch, channel) > 3 × mean_epoch(std)。
        % 沿用原算法；已人工标坏的试次也不进入后续计算。
        study = bst_get('Study', iStudy);
        good = {study.Data(~[study.Data.BadTrial]).FileName};
        good = bst_process('CallProcess', 'process_detectbad_std_xmag', good, [], 'std', '3');
        meg_ft_leadfield(iStudy, GridLoc, fullfile(outDir, 'aal2_grid.mat'));
        bst_process('CallProcess', 'process_noisecov', good, [], ...
            'baseline', [], 'datatimewindow', [], 'sensortypes', 'MEG', ...
            'target', 1, 'dcoffset', 1, 'identity', 1, 'copycond', 0, ...
            'copysubj', 0, 'copymatch', 0, 'replacefile', 1);
        % 对全部好 epoch 累积协方差；等长 epoch 等权，不先平均波形。
        bst_process('CallProcess', 'process_noisecov', good, [], ...
            'baseline', [], 'datatimewindow', [], 'sensortypes', 'MEG', ...
            'target', 2, 'dcoffset', 1, 'identity', 0, 'copycond', 0, ...
            'copysubj', 0, 'copymatch', 0, 'replacefile', 1);
        inverse = bst_inverse_linear_2018();
        inverse.InverseMethod = 'lcmv';
        inverse.InverseMeasure = 'nai';  % Pseudo Neural Activity Index
        inverse.SourceOrient = {'free'};
        inverse.NoiseMethod = 'diag';   % LCMV 界面的 Diagonal data covariance
        inverse.DataTypes = {'MEG'};
        inverse.Comment = 'PNAI: MEG';
        sources = bst_process('CallProcess', 'process_inverse_2018', good, [], ...
            'output', 1, 'inverse', inverse); % 共享 inverse kernel only
        sourceFiles = [sourceFiles, {sources.FileName}]; %#ok<AGROW>
        windows(end+1) = struct('raw_file', rawFile, ...
            'event_labels', {{selected.label}}, 'time_window', timeWindow, ...
            'event_count', nEvents, 'channel_source', channelSource.channel_file, ...
            'n_imported', numel(epochs), 'n_good', numel(good)); %#ok<SAGROW>
    end
    save(fullfile(outDir, 'conn', 'meg_windows.mat'), 'windows', 'skipped', 'sourceFiles', '-v7');
    db_save(1);
    % 部分被试目前仅有解剖/导入片段而无连续记录，仍完成图谱准备。
    if isempty(sourceFiles), continue; end

    % 每个会话独立估计空间滤波器，全部好 epoch 的连接矩阵等权平均。
    % PCA 在连接之前应用；不先对三方向取模，以保留相位信息。
    scouts = {atlasName, labels(:)'};
    common = {'timewindow', [], 'scouts', scouts, 'scoutfunc', 3, 'scouttime', 1};
    if ~resume || ~isfile(fullfile(outDir, 'conn', 'meg_pli.mat')) || ...
            ~isfile(fullfile(outDir, 'conn', 'meg_ciplv.mat'))
        % 本机旧版相位连接要求标量信号：区域 PCA 后再做三方向 PCA，保留符号。
        phaseFiles = meg_phase_scouts(sourceFiles, scouts);
        pli = bst_process('CallProcess', 'process_plv1n', phaseFiles, [], ...
            'timewindow', [], 'freqbands', bands, 'plvmethod', 'wpli', ...
            'keeptime', 0, 'plvmeasure', 2, 'outputmode', 3);
        export_connectivity(pli, fullfile(outDir, 'conn', 'meg_pli.mat'), labels, roi_ids, bands);
        ciplv = bst_process('CallProcess', 'process_plv1n', phaseFiles, [], ...
            'timewindow', [], 'freqbands', bands, 'plvmethod', 'ciplv', ...
            'keeptime', 0, 'plvmeasure', 2, 'outputmode', 3);
        export_connectivity(ciplv, fullfile(outDir, 'conn', 'meg_ciplv.mat'), labels, roi_ids, bands);
    end
    if ~resume || ~isfile(fullfile(outDir, 'conn', 'meg_aec.mat'))
        aec = bst_process('CallProcess', 'process_henv1n', sourceFiles, [], ...
            common{:}, 'removeevoked', 1, 'tfmeasure', 'hilbert', ...
            'edit', struct('Freqs', {bands}), 'tfsplit', 1, 'cohmeasure', 'oenv', ...
            'statdyn', 'static', 'win_length', 5, 'win_overlap', 50, ...
            'parallel', 0, 'outputmode', 2);
        export_connectivity(aec, fullfile(outDir, 'conn', 'meg_aec.mat'), labels, roi_ids, bands);
    end
end
db_save(1);
bst_report('Save', []);

function sources = imported_channels(subjectData, markBad)
% 用导入历史中的原始文件名匹配通道，避免依赖 ses/Spike 文件夹命名。
folders = dir(subjectData);
[~, subjectName] = fileparts(subjectData);
sources = struct('raw_base', {}, 'acquisition', {}, 'condition', {}, 'channel_file', {});
for i = 1:numel(folders)
    name = folders(i).name;
    if ~folders(i).isdir || startsWith(name, {'.', '@', 'conn180_'}), continue; end
    [study, ~] = bst_get('StudyWithCondition', ...
        fullfile(subjectName, name));
    if isempty(study.Channel), continue; end
    channel = in_bst_channel(study.Channel.FileName);
    if ~contains(channel.Comment, 'FieldTrip', 'IgnoreCase', true), continue; end
    % 排除平均文件；无 epoch 的会话仍可提供 FieldTrip 通道。
    trials = find(contains({study.Data.FileName}, '_trial'));
    basename = '';
    if ~isempty(trials)
        data = in_bst_data(study.Data(trials(1)).FileName, 'History');
        row = find(strcmp(data.History(:,2), 'import') & ...
            startsWith(data.History(:,3), 'Import from: '), 1);
        source = regexprep(data.History{row,3}, '^Import from: | \([^)]*\)$', '');
        [~, basename] = fileparts(source);
    end
    acquisition = regexp(basename, '\d{14}', 'match', 'once');
    sources(end+1) = struct('raw_base', basename, 'acquisition', acquisition, 'condition', name, ...
        'channel_file', study.Channel.FileName); %#ok<AGROW>
    % 原有已导入的会话同样执行 X-MAG 标坏，不改变这些会话的通道类型。
    trials = trials(~[study.Data(trials).BadTrial]);
    if markBad && ~isempty(trials)
        bst_process('CallProcess', 'process_detectbad_std_xmag', ...
            {study.Data(trials).FileName}, [], 'std', '3');
    end
end
end

function [window, count] = dense_window(times, prop, duration)
% 以采样点定义闭区间，避免 180 s 末端多导入一个采样点。
fs = prop.sfreq;
n = round(duration * fs);
limits = round(prop.times * fs);
eventSamples = unique(round(times(:) * fs));
candidates = unique(max(limits(1), min(eventSamples, limits(2) - n + 1)));
counts = arrayfun(@(s)sum(eventSamples >= s & eventSamples < s+n), candidates);
[count, best] = max(counts); % 并列时选择最早的窗口
window = [candidates(best), candidates(best)+n-1] / fs;
end

function export_connectivity(files, filename, labels, roi_ids, bands)
% Brainstorm 原生解压三角存储，再按统一 AAL2 标签顺序输出 N×N×频带。
tf = in_bst_timefreq(files(1).FileName);
n = numel(tf.RowNames);
full = process_compress_sym('Expand', tf.TF, n);
matrix = reshape(full, n, n, []);
[~, order] = ismember(labels, tf.RowNames);
connectivity = matrix(order, order, :);
connectivity = (connectivity + permute(connectivity, [2 1 3])) / 2;
brainstorm_file = files(1).FileName;
save(filename, 'connectivity', 'labels', 'roi_ids', 'bands', 'brainstorm_file', '-v7');
end
