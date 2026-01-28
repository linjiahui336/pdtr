function x_opt = fr_conjugate_gradient(f, grad_f, x0, alpha_max, c1, c2, tol)
    % FR 共轭梯度法实现
    % 输入参数：
    % f      - 目标函数句柄
    % grad_f - 梯度函数句柄
    % x0     - 初始点
    % alpha0 - 初始步长
    % c1, c2 - Wolfe 准则常数
    % tol    - 收敛容忍度

    % 初始化
    xk = x0;
    grad_fk = grad_f(xk);
    pk = -grad_fk;
    k = 0;
    while norm(grad_fk)^2 > tol
        er = norm(grad_fk)^2;
        % 计算 alpha_k 满足强 Wolfe 准则
        phi = @(a) f(xk+a*pk);
        dphi = @(a) grad_f(xk+a*pk)'*pk;
        alpha_k = strong_wolfe(phi, dphi, alpha_max, c1, c2);    
        % 更新 xk
        xk = xk + alpha_k * pk;        
        % 计算新的梯度
        grad_fk1 = grad_f(xk);        
        % 计算 beta_FR
        beta_FR = (grad_fk1' * grad_fk1) / (grad_fk' * grad_fk);        
        % 更新 pk
        pk = -grad_fk1 + beta_FR * pk;        
        % 更新梯度和迭代计数
        grad_fk = grad_fk1;
        k = k + 1;
    end
    x_opt = xk;  % 返回最优解
end

function alpha_star = strong_wolfe(phi, dphi, alpha_max, c1, c2)
    % 初始化
    alpha0 = 0;
    alpha1 = alpha_max / 2;
    i = 1;

    while true
        % 计算 phi(alpha_i)
        phi_alpha_i = phi(alpha1);
        
        % 检查条件
        if phi_alpha_i > phi(0) + c1 * alpha1 * dphi(0) 
            alpha_star = zoom(phi, dphi, alpha0, alpha1, c1, c2);
            return;
        end
        
        % 计算 dphi(alpha_i)
        dphi_alpha_i = dphi(alpha1);
        
        % 检查强 Wolfe 曲率条件
        if abs(dphi_alpha_i) <= -c2 * dphi(0)
            alpha_star = alpha1;
            return;
        end
        
        % 检查 dphi(alpha_i) >= 0
        if dphi_alpha_i >= 0
            alpha_star = zoom(phi, dphi, alpha1, alpha0, c1, c2);
            return;
        end
        
        % 选择新的 alpha_i
        alpha0 = alpha1;
        alpha1 = (alpha1 + alpha_max) / 2;
        i = i + 1;
    end
end

function alpha_star = zoom(phi, dphi, alpha_lo, alpha_hi, c1, c2)
    while true
        % 插值计算 alpha_j
        alpha_j = (alpha_lo + alpha_hi) / 2;
        
        % 计算 phi(alpha_j)
        phi_alpha_j = phi(alpha_j);
        
        % 检查条件
        if phi_alpha_j > phi(0) + c1 * alpha_j * dphi(0) 
            alpha_hi = alpha_j;
        else
            dphi_alpha_j = dphi(alpha_j);
            if abs(dphi_alpha_j) <= -c2 * dphi(0)
                alpha_star = alpha_j;
                return;
            end
            if dphi_alpha_j * (alpha_hi - alpha_lo) >= 0
                alpha_hi = alpha_lo;
            end
            alpha_lo = alpha_j;
        end
    end
end

