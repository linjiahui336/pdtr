function [break_case, s, hs] = tCG(x, grad, hess, Delta)
    % --- 初始化 ---
    n = length(x);
    s = zeros(n, 1);
    hs = zeros(n, 1); % 优化1：初始化 hs，随 s 一起更新
    r = grad;
    p = -grad;
    
    rr = r' * r;      % 缓存 r'*r
    ng = sqrt(rr);    % norm(grad)
    
    % 优化2：将 epsilon 的计算移出循环，并使用平方值避免循环内开方
    % 原逻辑: epsilon = min(0.35, sqrt(ng)*ng); 判断 norm(r) < epsilon*ng
    % 等价于: rr < (min(0.35, ng^1.5) * ng)^2
    tol_val = min(0.35, sqrt(ng)*ng) * ng;
    tol_sq = tol_val^2; 
    
    % 第一次 Hessian-Vector Product
    hp = hess * p; 
    
    break_case = 0; % 默认情况 (虽然理论上只会是 1, 2, 3)
    
    % --- 迭代过程 ---
    for k = 1:n
        % 曲率计算
        php = p' * hp;
        
        % --- Case 1: 负曲率 (Negative Curvature) ---
        if php <= 0
            pp = p' * p;
            sp = s' * p;
            ss = s' * s;
            % 求解 ||s + tau*p|| = Delta
            tau = (-sp + sqrt(sp^2 + pp*(Delta^2 - ss))) / pp;
            s = s + tau * p;
            hs = hs + tau * hp; % 同步更新 hs
            break_case = 1;
            return; % 直接返回，无需 break 后再处理
        end
        
        alpha = rr / php;
        s_new = s + alpha * p;
        ss_new = s_new' * s_new;
        
        % --- Case 2: 超出信赖域 (Trust Region Violation) ---
        if ss_new > Delta^2
            % 求解 ||s + tau*p|| = Delta (基于当前的 s 和 p)
            pp = p' * p;
            sp = s' * p;
            ss = s' * s;
            tau = (-sp + sqrt(sp^2 + pp*(Delta^2 - ss))) / pp;
            s = s + tau * p;
            hs = hs + tau * hp; % 同步更新 hs
            break_case = 2;
            return;
        end
        
        % --- 更新 s, hs, r ---
        s = s_new;
        hs = hs + alpha * hp; % 关键优化：利用线性性质 Hs_{k+1} = Hs_k + alpha * Hp_k
        
        r_old_sq = rr; % 保存旧的 r'*r 用于计算 beta
        r = r + alpha * hp;
        rr = r' * r;
        
        % --- Case 3: 满足精度收敛 (Convergence) ---
        if rr < tol_sq
            break_case = 3;
            return;
        end
        
        beta = rr / r_old_sq;
        p = -r + beta * p;
        
        % 准备下一次迭代
        % 优化3：如果是最后一次迭代，不需要再计算 Hp，节省一次 MVP
        if k < n
            hp = hess * p;
        end
    end
end