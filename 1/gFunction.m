function [Lg, g, gradg, hessg] = gFunction(N,M2,A)
%逻辑回归加2范数平方
% 定义参数

    % M2 = 200; % 样本数量
    % A = randn(M2, N);  
    %lambda = 1e-2;
    lambda = 0.5; % 正则化参数
    Lg = 2*lambda + 0.25 * norm(A)^2 / M2;
    
   
    H_reg = 2 * lambda * eye(N);
    
    g = @(y) objfunction(y, A, M2, lambda);
    gradg = @(y) gradfunction(y, A, M2, lambda);
    hessg = @(y) hessfunction(y, A, M2, H_reg);
end

function obj = objfunction(y, A, M2, lambda)
    Ay = A * y;
    obj = sum(log(1 + exp(-abs(Ay))) + max(0, -Ay)) / M2 + lambda * (y' * y);
end

function grad = gradfunction(y, A, M2, lambda)
    Ay = A * y;
    prob = 1 ./ (1 + exp(Ay));
    grad = (-A' * prob) / M2 + 2 * lambda * y;
end

% function hess = hessfunction(y, A, M2, H_reg)
%     Ay = A * y;
%     prob = 1 ./ (1 + exp(Ay));
%     W_diag = prob .* (1 - prob); % M2 x 1 的权重向量
%     hess = (A' * (W_diag .* A)) / M2 + H_reg;
% end
function hess = hessfunction(y, A, M2, H_reg)
    % 随机抽取 10% 的样本索引
    batch_size = floor(0.1 * M2);
    idx = randperm(M2, batch_size);    
    A_sub = A(idx, :);
    Ay_sub = A_sub * y;   
    prob = 1 ./ (1 + exp(Ay_sub));
    W_diag = prob .* (1 - prob); 
    hess = (A_sub' * (W_diag .* A_sub)) / batch_size + H_reg;

    % Ay = A * y;
    % prob = 1 ./ (1 + exp(Ay));
    % W_diag = prob .* (1 - prob); 
    % hess = (A' * (W_diag .* A)) / M2 + H_reg;

end