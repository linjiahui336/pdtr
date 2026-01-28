function x_opt = bfgs_optimization(f, grad_f, x0,tol)
    x = x0;
    n = length(x0);  % 变量的维度
    alpha_max = 10;
    c1 = 1e-4;
    c2 = 0.9;
    % 初始的 BFGS Hessian 近似矩阵（单位矩阵）
    H = eye(n);
    max_iter = 200;
    for k = 1:max_iter
        % 计算目标函数的值和梯度
        gradf = grad_f(x);
        
        % 检查收敛条件: 梯度范数小于 tol
        if norm(gradf, 2) < tol
            fprintf('BFGS法在第 %d 次迭代时收敛.\n', k);
            break;
        end
        
        % 计算搜索方向: d = - H * grad
        p = -H * gradf;   
        % 线搜索
         % 计算 alpha_k 满足强 Wolfe 准则
       
        phi = @(a) f(x+a*p);
        dphi = @(a) grad_f(x+a*p)'*p;
        alpha = strong_wolfe(phi, dphi, alpha_max, c1, c2);  
        %alpha = line_search(fun, grad_f, x, p);   
        % 更新解: x_new = x + alpha * p
        x_new = x + alpha * p;    
        % 计算新的梯度
        grad_new = grad_f(x_new);        
        % 计算 delta_x 和 delta_grad
        delta_x = x_new - x;
        delta_grad = grad_new - gradf;     
        % 更新 BFGS Hessian 近似矩阵
        rho = 1 / (delta_grad' * delta_x);
        H = (eye(n) - rho * delta_x * delta_grad') * H * (eye(n) - rho * delta_grad * delta_x') + rho * (delta_x * delta_x');        
        % 更新当前解
        x = x_new;
    end
    
    if k == max_iter
        warning('BFGS法达到最大迭代次数但未收敛.');
    end
    
    x_opt = x;
end
%%Armijo
% function alpha = line_search(fun, grad_f, x, p)
%     % 使用 
%     alpha = 1; % 初始步长
%     rho = 0.8; % 步长衰减因子
%     c = 1e-4; % Armijo 条件常数
% 
%     % 初始目标函数值
%     f_old = fun(x);
% 
%     % 线搜索过程：使用 Armijo 条件调整步长
%     while true
%         x_new = x + alpha * p;
%         f_new = fun(x_new);
% 
%         % Armijo 条件
%         if f_new <= f_old + c * alpha * p' * grad_f(x)
%             break;
%         else
%             alpha = alpha * rho; % 缩小步长
%         end
%     end
% end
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