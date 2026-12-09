function pet_prepare_robustness_atlases(subjects, atlasNames)
% 由 05_pet_atlas_robustness.py 调用；复用 Brainstorm 导入和既有 BST→Slicer 变换。

scriptDir = fileparts(mfilename('fullpath'));
projectDir = fileparts(scriptDir);
derivativesDir = fullfile(projectDir, 'derivatives');
bstDir = 'D:/Xmag/MEG_NeuroTool/MMAS/Brainstorm/brainstorm3';
% Hammers95：排除小脑、脑干/黑质、胼胝体和脑室，保留 84 个脑区。
hammersExcluded = [17 18 19 44:49 74 75];

addpath(bstDir);
if ~brainstorm('status'), brainstorm nogui; end
% 用户可能在其他项目工作；按本项目的数据库目录加载现有协议。
iProtocol = bst_get('Protocol', 'FuDanEpilepsy');
if isempty(iProtocol)
    protocol = db_template('ProtocolInfo');
    protocol.Comment = 'FuDanEpilepsy';
    protocol.SUBJECTS = fullfile(projectDir, 'brainstorm_db', 'FuDanEpilepsy', 'anat');
    protocol.STUDIES = fullfile(projectDir, 'brainstorm_db', 'FuDanEpilepsy', 'data');
    iProtocol = db_edit_protocol('load', protocol);
end
gui_brainstorm('SetCurrentProtocol', iProtocol);
addpath(scriptDir, '-begin');

for iAtlas = 1:numel(atlasNames)
    templateName = atlasNames{iAtlas};
    atlasKey = lower(templateName);
    excludeIds = [];
    if strcmp(templateName, 'Hammers95'), excludeIds = hammersExcluded; end
    for i = 1:numel(subjects)
        fprintf('\n%s / %s: prepare atlas\n', templateName, subjects{i});
        [~, iSubject] = bst_get('Subject', subjects{i});
        outDir = fullfile(derivativesDir, subjects{i});
        meg_prepare_atlas(iSubject, outDir, templateName, excludeIds);
        meg_register_atlas(outDir, atlasKey);
        db_save(1);
    end

    fprintf('\n%s: atlas preparation complete (%d subjects).\n', templateName, numel(subjects));
end
end
