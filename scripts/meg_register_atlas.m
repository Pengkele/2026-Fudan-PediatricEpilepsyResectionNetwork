function meg_register_atlas(outDir, atlasKey)
% mri_bst -> t1_slicer：优先复用这两个 MRI 已有的刚体变换，否则使用 SPM。
% 只修改内存中的图谱仿射；默认 AAL2，其他图谱复用同一 MRI 变换。
if nargin < 2, atlasKey = 'aal2'; end

addpath('D:/Xmag/MEG_NeuroTool/MMAS/Brainstorm/plugins/spm12/spm12', '-begin');
spm('defaults', 'PET');
spm_get_defaults('cmdline', true);

reference_file = fullfile(outDir, 't1_slicer.nii');
moving_file = fullfile(outDir, 'mri_bst.nii');
atlas_file = fullfile(outDir, [atlasKey, '_bst.nii']);
reference = spm_vol(reference_file);
moving = spm_vol(moving_file);
atlas = spm_vol(atlas_file);

transform_source_file = fullfile(outDir, 'space-slicer_coreg_transform.mat');
if isfile(transform_source_file)
    % 此文件已保存当前 mri_bst 到 t1_slicer 的世界坐标变换，无须重复估计。
    previous = load(transform_source_file, 'coregistration');
    rigid_bst_to_slicer = previous.coregistration.source_world_to_slicer_world;
    coreg_parameters = [];
    initial_translation_mm = [];
    registration_method = 'reuse_existing_source_world_to_slicer_world';
else
    % SPM 参数方向是参考 -> 移动；先平移体积中心，避免大原点偏移导致失配。
    reference_center = reference.mat * [(reference.dim(:) + 1) / 2; 1];
    moving_center = moving.mat * [(moving.dim(:) + 1) / 2; 1];
    initial_translation_mm = (moving_center(1:3) - reference_center(1:3))';
    flags = struct('cost_fun', 'nmi', 'sep', [4 2], ...
        'params', [initial_translation_mm, 0 0 0], 'fwhm', [7 7], 'graphics', false);
    coreg_parameters = spm_coreg(reference, moving, flags);
    % 取逆得到 BST -> Slicer 世界坐标方向。
    rigid_bst_to_slicer = inv(spm_matrix(coreg_parameters));
    registration_method = 'spm_nmi_rigid_volume_center_initialization';
    transform_source_file = '';
end
reference_voxel_to_world = reference.mat;
moving_voxel_to_world = moving.mat;
atlas.mat = rigid_bst_to_slicer * atlas.mat;
save(fullfile(outDir, [atlasKey, '_bst_to_slicer.mat']), 'rigid_bst_to_slicer', ...
    'coreg_parameters', 'reference_voxel_to_world', 'moving_voxel_to_world', ...
    'reference_file', 'moving_file', 'registration_method', ...
    'transform_source_file', 'initial_translation_mm', '-v7');

% which=1 只重采样第二个图像；interp=0 为最近邻，保持整数脑区编号。
flags = struct('interp', 0, 'wrap', [0 0 0], 'mask', 0, ...
    'mean', 0, 'which', 1, 'prefix', 'space-slicer_');
spm_reslice([reference; atlas], flags);
movefile(fullfile(outDir, ['space-slicer_', atlasKey, '_bst.nii']), ...
    fullfile(outDir, [atlasKey, '_slicer.nii']), 'f');
end
