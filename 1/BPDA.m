function [x,y,grad_norm,cputimes,iter_k,iiter_x,iiter_y,dis,dis1] = BPDA(x,y,tau0,sigma0,A,opts,iter_max,x_star,y_star)

[Lf,~,gradf,~] = fFunction(opts.N,opts.M1,opts.Ainer1); 
[Lg,~,gradg,~] = gFunction(opts.M,opts.M2,opts.Ainer2); 

% merit function
grad = @(x,y) norm(gradf(x)+ A'*y,2)^2 + norm(gradg(y)-A*x,2)^2;

grad_norm = zeros(iter_max,1);
cputimes = zeros(iter_max,1);
dis = zeros(iter_max,1);
dis1 = zeros(iter_max,1);

iter_k = 1;
iiter_x = 0;
iiter_y = 0;

grad_norm(1)=grad(x,y);
Win = opts.Win;
 cputimes(1)=0;
 udiff = [x-x_star;y-y_star];
 dis(1)=udiff'*Win*udiff;
dis1(1)=1;
cputimes(1)=0;


tau = tau0;
sigma = sigma0;
c = opts.c;
alpha = opts.alpha0;
eta = opts.eta0;

%% 迭代求解
while iter_k <= iter_max && cputimes(iter_k)<30 %&&  grad_norm(iter_k) >= 1e-5 %dis1(iter_k) > 1e-9
    tic;
    
    x_k = x; 
    y_k = y;
    
    inneriter_count_x = 0;
    inneriter_count_y = 0;
    
   
    while true
       
        g1 = @(u) gradf(u) + A'*y_k + (1/tau)*(u - x_k); 
       
        x_new = x_k; 
        z = x_new; 
        
        beta = Lf + (1/tau);
        kappa = beta*tau;
        t = (sqrt(kappa)-1)/(sqrt(kappa)+1);
        
        % 内层循环解 x
        curr_g1_norm = norm(g1(x_new),2)^2;
        while curr_g1_norm > 1e-12
            inneriter_count_x = inneriter_count_x + 1;
            z_old = z;
            z = x_new - g1(x_new)/beta;
            x_new = (1+t)*z - t*z_old;
            curr_g1_norm = norm(g1(x_new),2)^2;
        end
        
        % 计算 x 的差分
        xdif = x_new - x_k;
        x_m = x_new + xdif; % Extrapolation term: 2*x^{k+1} - x^k
        
        % --- 2. Update y^{k+1} ---
        % 目标：求解 prox_{sigma*g}(y_k + sigma * A * (2*x^{k+1} - x^k))
        g2 = @(v) gradg(v) - A*x_m + (1/sigma)*(v - y_k);
        
        y_new = y_k;
        z1 = y_new; 
        
        beta1 = Lg + (1/sigma);
        kappa1 = beta1*sigma;
        t1 = (sqrt(kappa1)-1)/(sqrt(kappa1)+1);
        
        curr_g2_norm = norm(g2(y_new),2)^2;
        while curr_g2_norm > 1e-12
            inneriter_count_y = inneriter_count_y + 1;
            z1_old = z1;
            z1 = y_new - g2(y_new)/beta1;
            y_new = (1+t1)*z1 - t1*z1_old;
            curr_g2_norm = norm(g2(y_new),2)^2;
        end
        
        ydif = y_new - y_k;
        
        % --- 3. Check Backtracking Condition (14) ---
   
        cdt = (0.5/tau)*c*(xdif'*xdif) - 2*ydif'*A*xdif + (0.5/sigma)*c*(ydif'*ydif);
        
        if cdt > 0
           
            x = x_new;
            y = y_new;
            break; 
        else
           
            tau = 0.5 * tau;
            sigma = 0.5 * sigma;
            
           
            if tau < 1e-20
                warning('Step size too small, stopping.');
                return;
            end
        end
    end
    
    % --- Update complete for iteration k ---
    iter_k = iter_k + 1;
    iiter_x = iiter_x + inneriter_count_x;
    iiter_y = iiter_y + inneriter_count_y;
    
    % Adaptive update parameters (Lines 6-8)
    p = - xdif/tau + A'*ydif;
    d = - ydif/sigma + A*xdif;
    pp = norm(p,2);
    dd = norm(d,2);
    
    if 2*pp < dd
        tau = tau*(1-alpha);
        sigma = sigma/(1-alpha);
        alpha = alpha*eta;
    elseif pp > 2*dd
        tau = tau/(1-alpha);
        sigma = sigma*(1-alpha);
        alpha = alpha*eta;
    end
    
    % Record stats
    elapsedTime = toc;
    cputimes(iter_k) = cputimes(iter_k - 1) + elapsedTime;
    grad_norm(iter_k) = grad(x,y);
    
    udiff1 = [x - x_k; y - y_k]; % x_k, y_k is x_old, y_old
    udiff = [x - x_star; y - y_star];
    
    dis(iter_k) = udiff'*Win*udiff;
    dis1(iter_k) = udiff1'*udiff1;
end

% 截取有效数据
cputimes = cputimes(1:iter_k);
dis = dis(1:iter_k);
grad_norm = grad_norm(1:iter_k);
end