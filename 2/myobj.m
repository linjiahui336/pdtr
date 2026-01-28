function [f, g] = myobj(x, fun, grad, lambda, y, x_old, tau)
    % 计算目标函数
    f =  fun(x) + lambda * x' * y + norm(x - x_old, 2)^2 / (2 * tau);
    if nargout>1
    % 计算梯度
    g =  grad(x) + lambda * y + (x - x_old) / tau;
    end
    end
