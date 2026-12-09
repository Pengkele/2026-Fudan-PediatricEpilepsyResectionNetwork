function phaseFiles = meg_phase_scouts(sourceFiles, scouts)
% 本机 2023 版 Brainstorm 的 PLV 类连接不接受 unconstrained 三方向信号。
% 先按 AEC 相同方式分别提取每个方向的 ROI PCA，再对 ROI 的三个方向
% 做一次 PCA，得到一条带符号时序；不取 norm，也不另做幅度归一化。
% 这是“区域空间 PCA -> 区域方向 PCA”，不是逐顶点方向 PCA。
% 每个 epoch 只提取一次，保存矩阵供 wPLI 和 ciPLV 共用。

phaseFiles = cell(1, numel(sourceFiles));
options = struct('TargetFunc', 'pca', 'isNorm', 0);
for iFile = 1:numel(sourceFiles)
    s = bst_process('LoadInputFile', sourceFiles{iFile}, scouts, [], options);
    nRoi = numel(s.RowNames);
    scalar = zeros(nRoi, size(s.Data, 2));
    for r = 1:nRoi
        scalar(r,:) = bst_scout_value(s.Data(3*r-2:3*r,:), ...
            'none', [], 3, 'pca', 0, s.RowNames{r});
    end

    matrix = db_template('matrixmat');
    matrix.Value = scalar;
    matrix.Description = s.RowNames(:);
    matrix.Time = s.Time;
    matrix.Comment = [s.Comment ' | ROI direction PCA'];
    matrix.ChannelFlag = ones(nRoi, 1);
    matrix.nAvg = s.nAvg;
    matrix.Leff = s.Leff;
    matrix.DisplayUnits = s.DisplayUnits;
    matrix.SurfaceFile = s.SurfaceFile;
    matrix.SourceFile = sourceFiles{iFile};
    matrix = bst_history('add', matrix, 'process', ...
        'ROI PCA per orientation, followed by signed PCA across ROI orientations (no norm)');
    matrix = bst_history('add', matrix, 'process', ['Source: ' sourceFiles{iFile}]);
    study = bst_get('Study', s.iStudy);
    phaseFiles{iFile} = bst_process('GetNewFilename', ...
        fileparts(study.FileName), 'matrix_phase_scout');
    bst_save(phaseFiles{iFile}, matrix, 'v6');
    db_add_data(s.iStudy, phaseFiles{iFile}, matrix);
end
end
