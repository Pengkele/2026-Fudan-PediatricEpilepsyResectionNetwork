function [GridLoc, atlasName, labels, roi_ids] = meg_prepare_atlas(iSubject, outDir, templateName, excludeIds)
% 个体图谱、5 mm 体积网格及 Brainstorm volume scouts；默认仍为原 AAL2。
% GridLoc 使用 SCS 米坐标；其他图谱的导出文件统一加小写图谱名前缀。
if nargin < 3, templateName = 'AAL2'; end
if nargin < 4, excludeIds = []; end
atlasKey = lower(templateName);

sSubject = bst_get('Subject', iSubject);
iAal = find(contains({sSubject.Anatomy.FileName}, [templateName, '_volatlas'], 'IgnoreCase', true), 1);
if isempty(iAal)
    templates = bst_get('MniAtlasDefaults');
    template = templates(strcmpi({templates.Name}, templateName));
    % 原生 MNI 图谱导入沿用个体已有的 MNI 映射，不弹出逐例说明窗口。
    [~, sAal] = import_mri(iSubject, template.FilePath, 'ALL-MNI-ATLAS', 0, 1, templateName);
else
    sAal = in_mri_bst(sSubject.Anatomy(iAal).FileName);
end

% 保留图谱原始编号顺序；各模态共享同一份标签表。
allNames = sAal.Labels(:, 2);
allIds = cell2mat(sAal.Labels(:, 1));
keep = allIds ~= 0 & ~strcmpi(allNames, 'Background') ...
    & ~startsWith(allNames, 'Cerebel', 'IgnoreCase', true) ...
    & ~startsWith(allNames, 'Vermis', 'IgnoreCase', true) ...
    & ~ismember(allIds, excludeIds);
excluded_ids = allIds(~keep & allIds ~= 0);
excluded_labels = allNames(~keep & allIds ~= 0);
labelTable = sAal.Labels(keep, :);
[roi_ids, order] = sort(cell2mat(labelTable(:, 1)));
labelTable = labelTable(order, :);
labels = labelTable(:, 2);
mask = ismember(sAal.Cube, roi_ids);
sAal.Cube(~mask) = 0;

% 格点从首体素中心出发，保持物理间距 5 mm，标签用最近邻取样。
dims = size(sAal.Cube);
step = 5 ./ sAal.Voxsize;
[x, y, z] = ndgrid(1:step(1):dims(1), 1:step(2):dims(2), 1:step(3):dims(3));
voxelGrid = [x(:), y(:), z(:)];
nearest = round(voxelGrid);
indices = sub2ind(dims, nearest(:, 1), nearest(:, 2), nearest(:, 3));
inside = mask(indices);
voxelGrid = voxelGrid(inside, :);
grid_roi_ids = double(sAal.Cube(indices(inside)));
GridLoc = cs_convert(sAal, 'voxel', 'scs', voxelGrid);
grid_spacing_mm = 5;
coordinate_system = 'SCS';
coordinate_units = 'm';
save(fullfile(outDir, [atlasKey, '_grid.mat']), 'GridLoc', 'grid_roi_ids', ...
    'labels', 'roi_ids', 'grid_spacing_mm', 'coordinate_system', 'coordinate_units', ...
    'templateName', 'excluded_ids', '-v7');

% 保留 MRI 原生 Header/InitTransf，确保与已导出的 mri_bst.nii 在同一空间。
sAal.Labels = [sAal.Labels(allIds == 0, :); labelTable];
out_mri_nii(sAal, fullfile(outDir, [atlasKey, '_bst.nii']), 'int16');
sMask = sAal;
sMask.Cube = uint8(mask);
out_mri_nii(sMask, fullfile(outDir, [atlasKey, '_mask_bst.nii']), 'uint8');
connDir = fullfile(outDir, 'conn');
if ~exist(connDir, 'dir')
    mkdir(connDir);
end
labelFile = [atlasKey, '_labels.mat'];
if strcmp(atlasKey, 'aal2'), labelFile = 'labels.mat'; end
save(fullfile(connDir, labelFile), 'labels', 'roi_ids', 'templateName', ...
    'excluded_ids', 'excluded_labels', '-v7');

% 直接按编号建立全部 scouts，避免 import_label 按名称重排或略过空 ROI。
atlasName = sprintf('Volume %d: %s', size(GridLoc, 1), templateName);
sAtlas = db_template('Atlas');
sAtlas.Name = atlasName;
sAtlas.Scouts = repmat(db_template('Scout'), 1, numel(roi_ids));
for i = 1:numel(roi_ids)
    sAtlas.Scouts(i).Vertices = find(grid_roi_ids == roi_ids(i))';
    sAtlas.Scouts(i).Label = labels{i};
    sAtlas.Scouts(i).Color = double(labelTable{i, 3}) ./ 255;
    sAtlas.Scouts(i).Function = 'PCA';
    % 依据标签末尾识别侧别；不按奇偶编号推断左右。
    side = upper(labels{i}(end));
    if ismember(side, 'LR'), sAtlas.Scouts(i).Region = [side, 'U']; end
end
% 空 ROI 保留标签和空 Vertices；不能用邻近脑区数据填补该节点。
nonempty = ~cellfun(@isempty, {sAtlas.Scouts.Vertices});
sAtlas.Scouts(nonempty) = panel_scout('SetScoutsSeed', sAtlas.Scouts(nonempty), GridLoc);
surfaceFile = sSubject.Surface(sSubject.iCortex).FileName;
sSurf = in_tess_bst(surfaceFile);
iAtlas = find(strcmp({sSurf.Atlas.Name}, atlasName), 1);
if isempty(iAtlas)
    iAtlas = numel(sSurf.Atlas) + 1;
end
% 批处理直接更新表面文件，避免 GUI 的当前 atlas/当前 surface 状态干扰。
sSurf.Atlas(iAtlas) = sAtlas;
atlasUpdate = struct('Atlas', sSurf.Atlas, 'iAtlas', iAtlas);
bst_save(file_fullpath(surfaceFile), atlasUpdate, 'v7', 1);
% 若该表面已经载入，则同步缓存，防止后续读取旧 scouts。
global GlobalData;
[~, iSurf] = bst_memory('GetSurface', surfaceFile);
if ~isempty(iSurf)
    GlobalData.Surface(iSurf).Atlas = sSurf.Atlas;
    GlobalData.Surface(iSurf).iAtlas = iAtlas;
    GlobalData.Surface(iSurf).isAtlasModified = 0;
end
end
