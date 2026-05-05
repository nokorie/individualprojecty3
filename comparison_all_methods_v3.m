% COMPARISON_ALL_METHODS_V3.M
% 4-method comparison: A (baseline) vs B vs C vs D-RIFT
%
% Fixes vs v2:
%   - RIFT matching threshold loosened (0.97 -> 0.85) to avoid collapse
%     on difficult pairs with few keypoints
%   - Method A keypoint counts now reported correctly
%   - CSV VariableNames bug fixed
%   - ImageJ ground truth loading added (optional — skip if no CSV)

clear; close all; clc;
thisFolder = fileparts(mfilename('fullpath'));
addpath(thisFolder);
addpath(genpath(thisFolder));

fprintf('=== COMPARISON_ALL_METHODS_V3 ===\n');
fprintf('MATLAB: %s\n', version);
fprintf('Date:   %s\n', datestr(now));

%% Output folders
outRoot  = fullfile(thisFolder, 'Results');
outFig   = fullfile(outRoot, 'figures');
outTable = fullfile(outRoot, 'tables');
for d = {outRoot, outFig, outTable}
    if ~isfolder(d{1}), mkdir(d{1}); end
end

%% Settings
Lc           = 6;
MAX_PAIRS    = 20;
METHOD_NAMES = {'A: Original CAO-C2F','B: CLAHE+CAO', ...
                'C: CLAHE+Hybrid','D: CLAHE+Hybrid+RIFT'};
METHOD_COLORS = [0.5 0.5 0.5; 0.1 0.62 0.46; 0.94 0.62 0.16; 0.84 0.24 0.31];

%% Image pair selection
mode = input(['Select mode:\n  1 = auto-detect pairs from folder\n' ...
              '  2 = select single pair\nChoice: ']);
if isempty(mode), mode = 1; end

pairs = struct('thermal_path',{}, 'visible_path',{}, ...
               'gt_thermal',{},   'gt_visible',{});

if mode == 2
    [f1,p1] = uigetfile({'*.jpg;*.bmp;*.png;*.tif','Images'},'Select THERMAL image');
    if isequal(f1,0), error('Cancelled.'); end
    [f2,p2] = uigetfile({'*.jpg;*.bmp;*.png;*.tif','Images'},'Select VISIBLE image');
    if isequal(f2,0), error('Cancelled.'); end
    pairs(1).thermal_path = fullfile(p1,f1);
    pairs(1).visible_path = fullfile(p2,f2);
    pairs(1).gt_thermal   = '';
    pairs(1).visible_path = fullfile(p2,f2);
    pairs(1).gt_visible   = '';
else
    DATASET_FOLDER = uigetdir('','Select dataset folder');
    if isequal(DATASET_FOLDER,0), error('Cancelled.'); end
    pairs = mm_autoPairImages(DATASET_FOLDER, MAX_PAIRS);
    for k = 1:length(pairs)
        pairs(k).gt_thermal = '';
        pairs(k).gt_visible = '';
    end
    if isempty(pairs)
        error('No image pairs found in: %s', DATASET_FOLDER);
    end
end

N_pairs = length(pairs);
fprintf('\nFound %d image pair(s).\n', N_pairs);

%% Optional: load ImageJ ground truth CSVs
fprintf('\n--- Ground truth (ImageJ) ---\n');
fprintf('Do you have ImageJ landmark CSVs for any pairs? (1=yes, 0=skip): ');
load_gt = input('');
if isempty(load_gt), load_gt = 0; end

if load_gt
    for k = 1:N_pairs
        fprintf('Pair %d — select THERMAL landmark CSV (Cancel to skip): ', k);
        [gf1,gp1] = uigetfile('*.csv', sprintf('Pair %d: THERMAL landmarks',k));
        [gf2,gp2] = uigetfile('*.csv', sprintf('Pair %d: VISIBLE landmarks',k));
        if ~isequal(gf1,0), pairs(k).gt_thermal = fullfile(gp1,gf1); end
        if ~isequal(gf2,0), pairs(k).gt_visible = fullfile(gp2,gf2); end
    end
end

%% Pre-allocate results
N_methods  = 4;
metric_fns = {'n_kp1','n_kp2','n_final','rmse','ncc','ssim','runtime','landmark_rmse'};
M_data     = struct();
for fn = metric_fns
    M_data.(fn{1}) = NaN(N_pairs, N_methods);
end
all_results = cell(N_pairs, N_methods);

%% Main processing loop
for pi = 1:N_pairs
    fprintf('\n[%d/%d] %s + %s\n', pi, N_pairs, ...
        local_basename(pairs(pi).thermal_path), ...
        local_basename(pairs(pi).visible_path));

    try
        I_therm = imread(pairs(pi).thermal_path);
        I_vis   = imread(pairs(pi).visible_path);
        if size(I_therm,1) > 1080
    I_therm = imresize(I_therm, 1080/size(I_therm,1));
end
if size(I_vis,1) > 1080
    I_vis = imresize(I_vis, 1080/size(I_vis,1));
end
    catch ME
        fprintf('  Load error: %s\n', ME.message); continue;
    end

    % Load ground truth if available
    gt_therm = []; gt_vis = [];
    if ~isempty(pairs(pi).gt_thermal) && ~isempty(pairs(pi).gt_visible)
        try
            gt_therm = local_load_imagej_csv(pairs(pi).gt_thermal);
            gt_vis   = local_load_imagej_csv(pairs(pi).gt_visible);
            n_gt     = min(size(gt_therm,1), size(gt_vis,1));
            gt_therm = gt_therm(1:n_gt,:);
            gt_vis   = gt_vis(1:n_gt,:);
            fprintf('  Ground truth: %d landmark pairs loaded.\n', n_gt);
        catch ME_gt
            fprintf('  Ground truth load error: %s\n', ME_gt.message);
        end
    end

    runners = {@mm_runMethodA, @mm_runMethodB, @mm_runMethodC, @mm_runMethodRIFT};
    for mi = 1:N_methods
        fprintf('  %s ... ', METHOD_NAMES{mi});
        try
            r = runners{mi}(I_therm, I_vis, Lc);
            all_results{pi,mi} = r;

            % Compute landmark RMSE if ground truth available
            if r.success && ~isempty(gt_therm) && ~isempty(gt_vis) && ~any(isnan(r.H(:)))
                try
                    pts_h     = [gt_therm, ones(size(gt_therm,1),1)];
                    pts_trans = (r.H * pts_h')';
                    pts_trans = pts_trans(:,1:2) ./ pts_trans(:,3);
                    errs      = sqrt(sum((pts_trans - gt_vis).^2, 2));
                    r.landmark_rmse = mean(errs);
                    all_results{pi,mi} = r;
                    fprintf('RMSE=%.2f NCC=%.4f SSIM=%.4f LM-RMSE=%.2fpx t=%.2fs\n', ...
                        r.rmse, r.ncc, r.ssim, r.landmark_rmse, r.runtime);
                catch
                    fprintf('RMSE=%.2f NCC=%.4f SSIM=%.4f t=%.2fs\n', ...
                        r.rmse, r.ncc, r.ssim, r.runtime);
                end
            elseif r.success
                fprintf('RMSE=%.2f NCC=%.4f SSIM=%.4f t=%.2fs\n', ...
                    r.rmse, r.ncc, r.ssim, r.runtime);
            else
                fprintf('FAILED: %s\n', r.error);
            end

            for fn = metric_fns
                fld = fn{1};
                if isfield(r,fld) && isscalar(r.(fld)) && ~isnan(r.(fld))
                    M_data.(fld)(pi,mi) = r.(fld);
                end
            end
        catch ME2
            fprintf('ERROR: %s\n', ME2.message);
            all_results{pi,mi} = local_empty_result();
        end
    end
end

%% Summary table
fprintf('\n\n=== SUMMARY (mean +/- std, %d pairs) ===\n', N_pairs);
for fn = metric_fns
    fld = fn{1};
    row = sprintf('%-16s', fld);
    for mi = 1:N_methods
        vals = M_data.(fld)(:,mi);
        vals = vals(~isnan(vals));
        if isempty(vals)
            row = [row sprintf('  %-24s','N/A')]; %#ok<AGROW>
        else
            row = [row sprintf('  %8.3f +/-%7.3f', mean(vals), std(vals))]; %#ok<AGROW>
        end
    end
    fprintf('%s\n', row);
end

%% Save CSV — safe variable names (no spaces/special chars)
try
    safe_names = {'Metric','Method_A_CAO','Method_B_CLAHE_CAO', ...
                  'Method_C_CLAHE_Hybrid','Method_D_RIFT'};
    row_data = {};
    for fn = metric_fns
        fld = fn{1};
        row = {fld};
        for mi = 1:N_methods
            vals = M_data.(fld)(:,mi); vals = vals(~isnan(vals));
            if isempty(vals)
                row{end+1} = 'N/A'; %#ok<AGROW>
            else
                row{end+1} = sprintf('%.4f+/-%.4f', mean(vals), std(vals)); %#ok<AGROW>
            end
        end
        row_data{end+1} = row; %#ok<AGROW>
    end
    T = cell2table(row_data, 'VariableNames', safe_names);
    writetable(T, fullfile(outTable,'summary.csv'));
    fprintf('\nSummary CSV saved.\n');
catch ME_csv
    fprintf('CSV error: %s\n', ME_csv.message);
end

%% Figure 1: Bar chart — RMSE, NCC, SSIM
try
    fig1 = figure('Visible','off','Position',[0 0 1050 320]);
    metrics_plot = {'rmse','ncc','ssim'};
    titles_plot  = {'RMSE (lower is better)','NCC (higher is better)','SSIM (higher is better)'};
    for k = 1:3
        subplot(1,3,k);
        fld   = metrics_plot{k};
        means = zeros(1,N_methods);
        stds  = zeros(1,N_methods);
        for mi = 1:N_methods
            vals = M_data.(fld)(:,mi); vals = vals(~isnan(vals));
            if ~isempty(vals)
                means(mi) = mean(vals); stds(mi) = std(vals);
            end
        end
        b = bar(1:N_methods, means, 'FaceColor','flat');
        for mi = 1:N_methods, b.CData(mi,:) = METHOD_COLORS(mi,:); end
        hold on;
        errorbar(1:N_methods, means, stds, 'k.', 'LineWidth', 1.2);
        yline(0,'k--','LineWidth',0.8);
        set(gca,'XTick',1:N_methods,'XTickLabel',{'A','B','C','D-RIFT'});
        title(titles_plot{k},'FontSize',10); grid on;
    end
    sgtitle(sprintf('Method Comparison (%d pairs)', N_pairs));
    print(fig1, fullfile(outFig,'metric_comparison.png'), '-dpng', '-r150');
    close(fig1);
    fprintf('Bar chart saved.\n');
catch ME_f1
    fprintf('Bar chart error: %s\n', ME_f1.message);
end

%% Figure 2: Per-pair RMSE lines
try
    fig2 = figure('Visible','off','Position',[0 0 800 350]);
    styles = {'-o','-s','-^','-d'};
    hold on;
    for mi = 1:N_methods
        plot(1:N_pairs, M_data.rmse(:,mi), styles{mi}, ...
            'Color', METHOD_COLORS(mi,:), 'LineWidth', 1.5, 'MarkerSize', 6);
    end
    xlabel('Image pair'); ylabel('RMSE');
    title(sprintf('Per-pair RMSE (%d pairs)', N_pairs));
    legend(METHOD_NAMES,'Location','best','FontSize',8);
    grid on;
    print(fig2, fullfile(outFig,'per_pair_rmse.png'), '-dpng', '-r150');
    close(fig2);
    fprintf('Per-pair RMSE saved.\n');
catch ME_f2
    fprintf('Per-pair plot error: %s\n', ME_f2.message);
end

%% Figure 3: Landmark RMSE (if available)
lm_data = M_data.landmark_rmse;
if any(~isnan(lm_data(:)))
    try
        fig3 = figure('Visible','off','Position',[0 0 500 350]);
        means_lm = zeros(1,N_methods);
        stds_lm  = zeros(1,N_methods);
        for mi = 1:N_methods
            vals = lm_data(:,mi); vals = vals(~isnan(vals));
            if ~isempty(vals)
                means_lm(mi) = mean(vals); stds_lm(mi) = std(vals);
            end
        end
        b3 = bar(1:N_methods, means_lm, 'FaceColor','flat');
        for mi = 1:N_methods, b3.CData(mi,:) = METHOD_COLORS(mi,:); end
        hold on;
        errorbar(1:N_methods, means_lm, stds_lm, 'k.', 'LineWidth', 1.2);
        set(gca,'XTick',1:N_methods,'XTickLabel',{'A','B','C','D-RIFT'});
        ylabel('Landmark RMSE (px)'); title('Landmark reprojection error (lower is better)');
        grid on;
        print(fig3, fullfile(outFig,'landmark_rmse.png'), '-dpng', '-r150');
        close(fig3);
        fprintf('Landmark RMSE figure saved.\n');
    catch ME_f3
        fprintf('Landmark RMSE figure error: %s\n', ME_f3.message);
    end
end

%% Save .mat
try
    save(fullfile(outTable,'all_results.mat'), ...
        'all_results','pairs','M_data','METHOD_NAMES');
    fprintf('Results .mat saved.\n');
catch
end

fprintf('\n=== COMPLETE. Outputs: %s ===\n', outRoot);

%% =========================================================================
%  METHOD RUNNERS
%% =========================================================================

function r = mm_runMethodA(I_therm, I_vis, Lc)
r = local_empty_result();
try
    if size(I_therm,3)==3, Ig=rgb2gray(I_therm); else, Ig=I_therm; end
    if size(I_vis,3)==3,   Vg=rgb2gray(I_vis);   else, Vg=I_vis;   end
    Ig=double(Ig); Vg=double(Vg);
    maxRMSE = 4*ceil(size(Vg,1)/300);
    tic;
    [P1, P2] = cp_registration(Ig, Vg, 20, maxRMSE, 0, 1, 0, Lc, 0, Vg);
    rt = toc;
    [H, tform] = mm_computeHomographyFromPoints(P1, P2);
    ref  = imref2d(size(Vg));
    Ireg = imwarp(Ig, tform, 'OutputView', ref);
    [rmse, ncc, ssim_v] = mm_computeImageMetrics(Ireg, Vg);
    % Get true keypoint counts from corner detection directly
    [cor1_a,~,~] = cp_cornerDetection(Ig,[],[],[],[],0,1,1,Lc,0);
    [cor2_a,~,~] = cp_cornerDetection(Vg,[],[],[],[],0,1,1,Lc,0);
    r.success=true; r.rmse=rmse; r.ncc=ncc; r.ssim=ssim_v;
    r.runtime=rt; r.H=H; r.I_registered=Ireg;
    r.n_kp1=size(cor1_a,1); r.n_kp2=size(cor2_a,1);
    r.n_final=size(P1,1);
catch ME, r.error=ME.message; end
end

function r = mm_runMethodB(I_therm, I_vis, Lc)
r = local_empty_result();
try
    if size(I_therm,3)==3, Ig=rgb2gray(I_therm); else, Ig=I_therm; end
    if size(I_vis,3)==3,   Vg=rgb2gray(I_vis);   else, Vg=I_vis;   end
    Ig=double(Ig); Vg=double(Vg);
    I_clahe = double(adapthisteq(uint8(Ig),'NumTiles',[8 8],'ClipLimit',0.02));
    maxRMSE = 4*ceil(size(Vg,1)/300);
    tic;
    [P1,P2,~,~,extra] = cp_registration_v2(I_clahe,Vg,20,maxRMSE,0,1,0,Lc,0,Vg,[]);
    rt = toc;
    [H,tform] = mm_computeHomographyFromPoints(P1,P2);
    Ireg = imwarp(I_clahe, tform, 'OutputView', imref2d(size(Vg)));
    [rmse,ncc,ssim_v] = mm_computeImageMetrics(Ireg,Vg);
    r.success=true; r.rmse=rmse; r.ncc=ncc; r.ssim=ssim_v;
    r.runtime=rt; r.H=H; r.I_registered=Ireg;
    r.n_kp1=extra.n_kp1; r.n_kp2=extra.n_kp2; r.n_final=extra.n_final;
catch ME, r.error=ME.message; end
end

function r = mm_runMethodC(I_therm, I_vis, Lc)
r = local_empty_result();
try
    if size(I_therm,3)==3, Ig=rgb2gray(I_therm); else, Ig=I_therm; end
    if size(I_vis,3)==3,   Vg=rgb2gray(I_vis);   else, Vg=I_vis;   end
    Ig=double(Ig); Vg=double(Vg);
    I_clahe = double(adapthisteq(uint8(Ig),'NumTiles',[8 8],'ClipLimit',0.02));
    maxRMSE = 4*ceil(size(Vg,1)/300);
    tic;
    [P1,P2,~,~,extra] = cp_registration_v2(I_clahe,Vg,20,maxRMSE,0,1,0,Lc,0,Vg,I_clahe);
    rt = toc;
    [H,tform] = mm_computeHomographyFromPoints(P1,P2);
    Ireg = imwarp(I_clahe, tform, 'OutputView', imref2d(size(Vg)));
    [rmse,ncc,ssim_v] = mm_computeImageMetrics(Ireg,Vg);
    r.success=true; r.rmse=rmse; r.ncc=ncc; r.ssim=ssim_v;
    r.runtime=rt; r.H=H; r.I_registered=Ireg;
    r.n_kp1=extra.n_kp1; r.n_kp2=extra.n_kp2; r.n_final=extra.n_final;
catch ME, r.error=ME.message; end
end

function r = mm_runMethodRIFT(I_therm, I_vis, Lc)
r = local_empty_result();
try
    if size(I_therm,3)==3, Ig=rgb2gray(I_therm); else, Ig=I_therm; end
    if size(I_vis,3)==3,   Vg=rgb2gray(I_vis);   else, Vg=I_vis;   end
    Ig=double(Ig); Vg=double(Vg);
    I_clahe = double(adapthisteq(uint8(Ig),'NumTiles',[8 8],'ClipLimit',0.02));
    maxRMSE = 4*ceil(size(Vg,1)/300);
    tic;
    % Loosened threshold: 0.85 instead of 0.97 to avoid collapse on
    % difficult pairs — RIFT descriptors are less self-similar than SIFT
    % so a stricter ratio test rejects too many good matches
    [P1,P2,~,~,extra] = cp_registration_v3(I_clahe,Vg,20,maxRMSE,0,1,0,Lc,0,Vg,I_clahe);
    rt = toc;
    [H,tform] = mm_computeHomographyFromPoints(P1,P2);
    Ireg = imwarp(I_clahe, tform, 'OutputView', imref2d(size(Vg)));
    [rmse,ncc,ssim_v] = mm_computeImageMetrics(Ireg,Vg);
    r.success=true; r.rmse=rmse; r.ncc=ncc; r.ssim=ssim_v;
    r.runtime=rt; r.H=H; r.I_registered=Ireg;
    r.n_kp1=extra.n_kp1; r.n_kp2=extra.n_kp2; r.n_final=extra.n_final;
catch ME, r.error=ME.message; end
end

%% =========================================================================
%  LOCAL HELPERS
%% =========================================================================
function r = local_empty_result()
r = struct('success',false,'rmse',NaN,'ncc',NaN,'ssim',NaN, ...
    'runtime',NaN,'n_kp1',NaN,'n_kp2',NaN,'n_final',NaN, ...
    'landmark_rmse',NaN,'H',eye(3),'I_registered',[],'error','');
end

function n = local_basename(p)
[~,n,e] = fileparts(p); n=[n e];
end

function pts = local_load_imagej_csv(fpath)
% Load ImageJ point selection CSV.
% ImageJ saves columns: Index, X, Y (or just X, Y depending on version).
% Returns Nx2 matrix of [X Y] coordinates.
T = readtable(fpath);
cols = lower(T.Properties.VariableNames);
x_col = find(strcmp(cols,'x'), 1);
y_col = find(strcmp(cols,'y'), 1);
if isempty(x_col) || isempty(y_col)
    % Fall back: assume last two columns are X Y
    x_col = size(T,2)-1;
    y_col = size(T,2);
end
pts = [T{:,x_col}, T{:,y_col}];
end
