clc; clear;

% =========================================================================
% 0. 初始化全局统计变量
% =========================================================================
num_trials = 10;
thresholds = [1e-3, 1e-6, 1e-9, 1e-12];
% 算法列表 (按您要求的顺序: PDA, LPDA1, PPDTR, LPDA2, PDTR)
% 数据存储: [Trial, Algo, Threshold, Metric(1=Time, 2=Iter, 3=Error)]
All_Stats = nan(num_trials, 5, 4, 3); 

fprintf('开始 10 次测试...\n');

% =========================================================================
% 1. 循环测试 (Trial Loop)
% =========================================================================
for trial = 1:num_trials
    fprintf('=== Trial %d / %d ===\n', trial, num_trials);
    rng(23+trial); % 设定随机种子 
    
    % --- 1.1 数据与问题设置 (您提供的原始代码) ---
    M = 200;
    N = 200; 
    A = triu(rand(M,N));
    
    % 打印条件数 (可选)
     real_cond = cond(A);
     fprintf('实际条件数: %.2e\n', real_cond);

    x = 0.01*randn(N,1);
    y = 0.01*randn(M,1);
    
    opts.N = N;
    opts.M = M;
    opts.M1 = 200; % 样本数量
    opts.Ainer1 = randn(opts.M1, opts.N); 
    opts.M2 = 200; % 样本数量
    opts.Ainer2 = randn(opts.M2, opts.M);
    
    % 获取函数句柄
    [Lf, f, gradf, hessf] = fFunction(N, opts.M1, opts.Ainer1); 
    [Lg, g, gradg, hessg] = gFunction(M, opts.M2, opts.Ainer2);
    
    opts.theta = 0; % 默认 theta
    
    % --- 1.2 参数设置 (保持您的原始设置) ---
    opts.rho = 1.99; 
    opts.eta1 = 1.35; 
    opts.eta2 = 2.5; 
    opts.Deltax = 10;
    opts.Deltay = 10;
    opts.c = 0; 
    opts.Lf = Lf; 
    opts.Lg = Lg; 
    opts.L = norm(A,2);
    opts.TOLx = 1e-6;
    opts.TOLy = 1e-6;
    opts.c = 0.9;
    opts.alpha0 = 0.95;
    opts.eta0 = 0.95; 
    
    density = 0.2; 
    B = sprand(M+N, M+N, density);
    B = (B + B')/2; 
    B = B + 50*speye(M+N);
    % isPositiveDefinite = all(eig(full(B)) > 0); 
    opts.W = B; 
    opts.Win = inv(opts.W);

    % --- 1.3 计算 Ground Truth (lsqnonlin) ---
    kkt_fun = @(z) [ gradf(z(1:N)) + A'*z(N+1:end);
                     A*z(1:N) - gradg(z(N+1:end)) ];
    
    opts_lm = optimoptions('lsqnonlin', 'Algorithm', 'levenberg-marquardt', ...
        'FunctionTolerance', 1e-20, 'StepTolerance', 1e-20, ...
        'Display', 'off'); % 改为 off 防止刷屏
        
    % fprintf('正在计算 Ground Truth...\n');
    z_star = lsqnonlin(kkt_fun, zeros(N+M, 1), [], [], opts_lm);
    x_star = z_star(1:N);
    y_star = z_star(N+1:end);
     fprintf('Ground Truth 梯度残差: %.2e\n', norm(kkt_fun(z_star)));

    % --- 1.4 运行算法并记录数据 ---
    iter_max_generic = 50000;
 %%   
    % 1. PDA (CP)
    % tau_cp = 0.02; sigma_cp = 0.99/(tau_cp*norm(A'*A));
    % [~,~,~,time_cp,iter_cp,~,~,dis_cp,~] = CP(x,y,tau_cp,sigma_cp,A,opts,iter_max_generic,x_star,y_star);
    % All_Stats(trial, 1, :, :) = extract_metrics(dis_cp, time_cp, thresholds);

    %2. LPDA1
    sigma_1 = 0.04; tau_1 = 1/(opts.Lf + sigma_1*norm(A'*A));
    % LPDA1返回 [x,y,grad_norm,cputimes,iter_k,dis,dis1]
    [~,~,~,time_l1,iter_l1,dis_l1,~] = LPDA1(x,y,tau_1,sigma_1,A,opts,3000000,x_star,y_star); % iter_max 设置大一点
    All_Stats(trial, 2, :, :) = extract_metrics(dis_l1, time_l1, thresholds);
    % 
    % 3. PPDTR
    tau_ppdtr = 0.04; sigma_ppdtr_val = 0.99/(tau_ppdtr*norm(A'*A));
    [~,~,~,time_pp,iter_pp,~,~,dis_pp,~] = ppdtr(x,y,A,opts,sigma_ppdtr_val,iter_max_generic,x_star,y_star);
    All_Stats(trial, 3, :, :) = extract_metrics(dis_pp, time_pp, thresholds);
    
    % 4. LPDA2
    sigma_2 = 0.08; llsig = norm(A'*A)/((1/sigma_2)-opts.Lg); tau_2 = 1/(opts.Lf + llsig);
    [~,~,~,time_l2,iter_l2,dis_l2,~] = LPDA2(x,y,tau_2,sigma_2,A,opts,3000000,x_star,y_star);
    All_Stats(trial, 4, :, :) = extract_metrics(dis_l2, time_l2, thresholds);

    % 5. PDTR
    [~,~,~,time_pd,iter_pd,~,~,dis_pd,~] = pdtr(x,y,A,opts,iter_max_generic,x_star,y_star);
    All_Stats(trial, 5, :, :) = extract_metrics(dis_pd, time_pd, thresholds);

    fprintf('Trial %d 完成.\n', trial);
end

% =========================================================================
% 2. 计算平均值
% =========================================================================
% squeeze后维度: 5(Algo) x 4(Threshold) x 3(Metrics)
Avg_Stats = squeeze(mean(All_Stats, 1, 'omitnan'));

% =========================================================================
% 3. 生成 LaTeX 表格
% =========================================================================
fprintf('\n\n%% === LaTeX Table Code (Average over 10 trials) ===\n');
fprintf('\\begin{table}[htbp]\n');
fprintf('  \\centering\n');
fprintf('  \\caption{Average performance comparison of five algorithms under different precision levels.}\n');
fprintf('  \\label{tab:avg_performance}\n');
fprintf('  \\renewcommand{\\arraystretch}{1.2}\n');
fprintf('  \\setlength{\\tabcolsep}{0pt}\n');
fprintf('  \\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}ccccccc}\n');
fprintf('    \\toprule\n');
fprintf('    \\multirow{2}{*}{\\textbf{Precision}} & \\multirow{2}{*}{\\textbf{Indicator}} & \\multicolumn{5}{c}{\\textbf{Algorithms}} \\\\\n');
fprintf('    \\cmidrule{3-7}\n');
fprintf('    & & \\textbf{PDA} & \\textbf{LPDA1} & \\textbf{PPDTR} & \\textbf{LPDA2} & \\textbf{PDTR} \\\\\n');
fprintf('    \\midrule\n');

thres_strs = {'10^{-3}', '10^{-6}', '10^{-9}', '10^{-12}'};

for t = 1:4
    % --- Iter ---
    fprintf('    \\multirow{3}{*}{$%s$} \n', thres_strs{t});
    fprintf('    & Iter  ');
    for alg = 1:5
        val = Avg_Stats(alg, t, 2);
        if isnan(val), fprintf(' & -- '); else, fprintf(' & %d ', round(val)); end
    end
    fprintf(' \\\\\n');
    
    % --- Time ---
    fprintf('    & Time  ');
    for alg = 1:5
        val = Avg_Stats(alg, t, 1);
        if isnan(val), fprintf(' & -- '); else, fprintf(' & %.4f ', val); end
    end
    fprintf(' \\\\\n');
    
    % --- Error ---
    fprintf('    & Error ');
    for alg = 1:5
        val = Avg_Stats(alg, t, 3);
        if isnan(val), fprintf(' & -- '); else, fprintf(' & %.2e ', val); end
    end
    fprintf(' \\\\\n');
    
    if t < 4
        fprintf('    \\midrule\n');
    end
end

fprintf('    \\bottomrule\n');
fprintf('  \\end{tabular*}\n');
fprintf('\\end{table}\n');

% =========================================================================
% 辅助函数: 提取特定精度下的指标
% =========================================================================
function res = extract_metrics(dis_vec, time_vec, thresholds)
    % res: 4 x 3 (4个阈值 x [Time, Iter, Error])
    res = nan(4, 3);
    
    % 确保向量长度对齐 (以防万一)
    len = min(length(dis_vec), length(time_vec));
    dis_vec = dis_vec(1:len);
    time_vec = time_vec(1:len);
    iter_indices = 1:len; % 假设 iter_k 是连续增加的
    
    for i = 1:length(thresholds)
        % 找到第一个 <= 阈值的索引
        idx = find(dis_vec <= thresholds(i), 1);
        
        if ~isempty(idx)
            res(i, 1) = time_vec(idx);      % Time
            res(i, 2) = iter_indices(idx);  % Iter
            res(i, 3) = dis_vec(idx);       % Error
        end
    end
end