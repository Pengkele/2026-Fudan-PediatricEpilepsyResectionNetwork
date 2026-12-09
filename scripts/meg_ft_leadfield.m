function HeadModelFile = meg_ft_leadfield(iStudy, GridLoc, GridFile)
% 使用已有内颅骨表面和指定 AAL2 网格计算 FieldTrip single-shell leadfield。
% GridLoc 必须是 Brainstorm SCS 坐标，单位米；GridFile 是对应的导出文件。
% 原生 process_ft_prepare_leadfield 会重新生成网格，因此这里只改用传入网格，
% 其余转换、FieldTrip 计算及数据库登记沿用该 process 的原生函数。

bst_plugin('Install', 'fieldtrip');
[~, iChanStudy] = bst_get('ChannelForStudy', iStudy);
sStudy = bst_get('Study', iChanStudy);
sSubject = bst_get('Subject', sStudy.BrainStormSubject);
ChannelMat = in_bst_channel(sStudy.Channel.FileName);
[~, ftGrad] = out_fieldtrip_channel(ChannelMat);
ftGeometry = out_fieldtrip_tess({sSubject.Surface(sSubject.iInnerSkull).FileName});

cfg = [];
cfg.method = 'singleshell';
cfg.grad = ftGrad;
ftHeadmodelMeg = ft_prepare_headmodel(cfg, ftGeometry);

ftGrid = struct('pos', GridLoc, 'inside', 1:size(GridLoc, 1), 'unit', 'm');
cfg = [];
cfg.grad = ftGrad;
cfg.grid = ftGrid;
cfg.headmodel = ftHeadmodelMeg;
ftLeadfield = ft_prepare_leadfield(cfg);

% FieldTrip 输出通道按名称放回 Brainstorm 原始通道顺序。
[~, iMeg] = ismember(ftLeadfield.label, {ChannelMat.Channel.Name});
Gain = nan(numel(ChannelMat.Channel), 3 * size(GridLoc, 1));
Gain(iMeg, :) = [ftLeadfield.leadfield{:}];

HeadModelMat = db_template('headmodelmat');
HeadModelMat.Comment = 'ft_singleshell (AAL2 5mm volume)';
HeadModelMat.MEGMethod = 'singleshell';
HeadModelMat.EEGMethod = '';
HeadModelMat.Gain = Gain;
HeadModelMat.HeadModelType = 'volume';
HeadModelMat.GridLoc = GridLoc;
HeadModelMat.GridOrient = [];
HeadModelMat.GridOptions = struct('Method', 'user', 'Resolution', 0.005, ...
    'FileName', GridFile);
HeadModelMat.SurfaceFile = sSubject.Surface(sSubject.iCortex).FileName;
HeadModelMat.ftHeadmodelMeg = ftHeadmodelMeg;
HeadModelMat.ftHeadmodelEeg = [];
HeadModelMat.Param = [];
HeadModelMat = bst_history('add', HeadModelMat, 'compute', ...
    'FieldTrip single shell; imported AAL2 5mm SCS grid');

HeadModelFile = file_unique(fullfile(fileparts(file_fullpath(sStudy.FileName)), ...
    'headmodel_vol_ft_singleshell_aal2.mat'));
bst_save(HeadModelFile, HeadModelMat, 'v7');
newHeadModel = db_template('HeadModel');
newHeadModel.FileName = file_win2unix(file_short(HeadModelFile));
newHeadModel.Comment = HeadModelMat.Comment;
newHeadModel.HeadModelType = 'volume';
newHeadModel.MEGMethod = 'singleshell';
newHeadModel.EEGMethod = '';
sStudy.HeadModel(end + 1) = newHeadModel;
sStudy.iHeadModel = numel(sStudy.HeadModel);
bst_set('Study', iChanStudy, sStudy);
panel_protocols('UpdateNode', 'Study', iChanStudy);
db_save();
end
