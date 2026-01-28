%% 截断共轭梯度法 (Optimized Steihaug-Toint tCG)
function [break_case, s, hs] = tCG(x, grad, hess, Delta)
    % --- 1. 初始化 ---
    n = length(x);
    s = zeros(n, 1);
    hs = zeros(n, 1); % 维护 H*s，避免最后重新计算
    
    r = grad;
    p = -grad;
    
    % 预计算常数，移出循环
    norm_grad = norm(grad, 2);
    rr = r' * r; % r'*r，用于计算 alpha 和 beta
    
    % 容差计算 (原始逻辑: min(0.35, sqrt(norm_grad)*norm_grad))
    % 这里平方容差，避免在循环中开方比较: ||r|| < eps * ||g|| <=> ||r||^2 < eps^2 * ||g||^2
    epsilon_val = min(0.35, sqrt(norm_grad) * norm_grad);
    tolerance_sq = (epsilon_val * norm_grad)^2;
    
    % 第一次 HVP
    hp = hess(x, p); 
    
    break_case = 0;
    iter_max = n; % 通常 tCG 最多迭代 n 次
    
    % --- 2. 迭代过程 ---
    for k = 1:iter_max
        % 曲率计算 (Curvature)
        php = p' * hp;
        
        % --- Case 1: 负曲率 (Negative Curvature) ---
        if php <= 0
            pp = p' * p;
            sp = s' * p;
            ss = s' * s;
            
            % 求解 ||s + tau*p|| = Delta 的正根
            % 方程: tau^2*pp + 2*tau*sp + (ss - Delta^2) = 0
            tau = (-sp + sqrt(sp^2 + pp * (Delta^2 - ss))) / pp;
            
            s = s + tau * p;
            hs = hs + tau * hp; % 利用线性更新 hs
            break_case = 1;
            return; % 直接返回，无需 break
        end
        
        % 计算步长 alpha
        alpha = rr / php;
        
        s_new = s + alpha * p;
        ss_new = s_new' * s_new;
        
        % --- Case 2: 超出信赖域 (Trust Region Violation) ---
        if ss_new > Delta^2
            pp = p' * p;
            sp = s' * p;
            ss = s' * s;
            
            tau = (-sp + sqrt(sp^2 + pp * (Delta^2 - ss))) / pp;
            
            s = s + tau * p;
            hs = hs + tau * hp; % 利用线性更新 hs
            break_case = 2;
            return;
        end
        
        % --- 更新迭代变量 ---
        s = s_new;
        hs = hs + alpha * hp; % 关键优化: Hs_{k+1} = Hs_k + alpha * Hp_k
        
        r_old_sq = rr; % 缓存旧的 r'*r
        r = r + alpha * hp;
        rr = r' * r;   % 新的 r'*r
        
        % --- Case 3: 满足精度收敛 (Convergence) ---
        if rr < tolerance_sq
            break_case = 3;
            return;
        end
        
        % 准备下一次迭代
        beta = rr / r_old_sq;
        p = -r + beta * p;
        
        % 优化：如果是最后一次迭代，不需要再算 Hp，省一次 HVP
        if k < iter_max
            hp = hess(x, p);
        end
    end
end