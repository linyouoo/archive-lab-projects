-- 宠物寄养管理系统


-- 创建数据库
CREATE DATABASE IF NOT EXISTS pet_foster_system;
USE pet_foster_system;

-- 创建表结构

-- 宠主表
CREATE TABLE pet_owner (
    owner_id INT PRIMARY KEY,
    owner_name VARCHAR(50) NOT NULL,
    phone VARCHAR(11) NOT NULL UNIQUE,
    id_card VARCHAR(18) NOT NULL UNIQUE,
    address VARCHAR(200),
    register_time DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    auth_status CHAR(1) NOT NULL DEFAULT 'N' CHECK(auth_status IN ('Y','N'))
);

-- 宠物表
CREATE TABLE pet (
    pet_id INT PRIMARY KEY,
    owner_id INT NOT NULL,
    pet_name VARCHAR(50) NOT NULL,
    breed VARCHAR(50) NOT NULL,
    gender CHAR(2) CHECK (gender IN ('公','母','绝育')),
    age INT NOT NULL,
    weight DECIMAL(5,2) NOT NULL,
    health_status VARCHAR(100) NOT NULL DEFAULT '健康',
    diet_taboo VARCHAR(200),
    vaccine_due DATE NOT NULL,
    create_time DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (owner_id) REFERENCES pet_owner(owner_id)
);

-- 寄养点表
CREATE TABLE foster_home (
    foster_id INT PRIMARY KEY,
    foster_name VARCHAR(100) NOT NULL,
    address VARCHAR(200) NOT NULL,
    contact_person VARCHAR(50) NOT NULL,
    contact_phone VARCHAR(11) NOT NULL UNIQUE,
    service_type VARCHAR(100) NOT NULL,
    capacity INT NOT NULL DEFAULT 10,
    price_standard DECIMAL(6,2) NOT NULL,
    star_rating DECIMAL(2,1) CHECK(star_rating BETWEEN 1 AND 5),
    audit_status CHAR(1) NOT NULL DEFAULT 'P' CHECK(audit_status IN ('Y','N','P'))
);

-- 寄养订单表
CREATE TABLE foster_order (
    order_id BIGINT PRIMARY KEY,
    owner_id INT NOT NULL,
    pet_id INT NOT NULL,
    foster_id INT NOT NULL,
    service_type VARCHAR(50) NOT NULL,
    start_date DATE NOT NULL,
    end_date DATE NOT NULL,
    order_status VARCHAR(20) NOT NULL CHECK (order_status IN ('预约中','已接单','服务中','已完成','已取消')),
    pay_amount DECIMAL(8,2) NOT NULL DEFAULT 0,
    pay_time DATETIME,
    extra_service VARCHAR(200),
    FOREIGN KEY (owner_id) REFERENCES pet_owner(owner_id),
    FOREIGN KEY (pet_id) REFERENCES pet(pet_id),
    FOREIGN KEY (foster_id) REFERENCES foster_home(foster_id)
);

-- 服务日志表
CREATE TABLE service_log (
    log_id BIGINT PRIMARY KEY,
    order_id BIGINT NOT NULL,
    record_time DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    service_content VARCHAR(500) NOT NULL,
    attachment_url VARCHAR(500),
    recorder VARCHAR(50) NOT NULL,
    FOREIGN KEY (order_id) REFERENCES foster_order(order_id)
);

-- 合作兽医表
CREATE TABLE veterinarian (
    vet_id INT PRIMARY KEY,
    vet_name VARCHAR(50) NOT NULL,
    hospital VARCHAR(100) NOT NULL,
    specialty VARCHAR(100) NOT NULL,
    phone VARCHAR(11) NOT NULL UNIQUE,
    auth_status CHAR(1) NOT NULL DEFAULT 'N' CHECK(auth_status IN ('Y','N'))
);

-- 评价表
CREATE TABLE evaluation (
    eval_id INT PRIMARY KEY,
    order_id BIGINT NOT NULL UNIQUE,
    score INT NOT NULL CHECK(score BETWEEN 1 AND 5),
    eval_content VARCHAR(500),
    eval_time DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (order_id) REFERENCES foster_order(order_id)
);

SET @pet_start_id = 80000001;
SET @order_start_id = 202400000001;
SET @log_start_id = 9000000001;

-- 创建索引

-- 订单状态+寄养点索引
CREATE INDEX idx_order_foster_status ON foster_order(foster_id, order_status);

-- 宠物疫苗到期日索引
CREATE INDEX idx_pet_vaccine_due ON pet(vaccine_due);

-- 创建视图

-- 宠物寄养详情视图
CREATE VIEW view_pet_foster_detail AS
SELECT
    po.owner_name, po.phone,
    p.pet_id, p.pet_name, p.breed, p.health_status, p.diet_taboo,
    fo.order_id, fo.service_type, fo.start_date, fo.end_date, fo.order_status, fo.pay_amount,
    fh.foster_name, fh.address, fh.contact_phone, fh.star_rating
FROM pet_owner po
JOIN pet p ON po.owner_id = p.owner_id
JOIN foster_order fo ON p.pet_id = fo.pet_id
JOIN foster_home fh ON fo.foster_id = fh.foster_id;

-- 寄养点服务统计视图
CREATE VIEW view_foster_service_stat AS
SELECT
    fh.foster_id, fh.foster_name,
    COUNT(fo.order_id) AS order_count,
    AVG(e.score) AS avg_score,
    SUM(fo.pay_amount) AS total_income
FROM foster_home fh
LEFT JOIN foster_order fo ON fh.foster_id = fo.foster_id
LEFT JOIN evaluation e ON fo.order_id = e.order_id
GROUP BY fh.foster_id, fh.foster_name;

-- 插入测试数据

-- 插入宠主数据
INSERT INTO pet_owner(owner_id, owner_name, phone, id_card, address, auth_status) VALUES(1000000001, '陈阳', '13800138001', '110101199001011234', '北京市朝阳区建国路88号', 'Y');
INSERT INTO pet_owner(owner_id, owner_name, phone, id_card, address, auth_status) VALUES(1000000002, '林晚', '13900139002', '310101199505055678', '上海市浦东新区张江路100号', 'Y');
INSERT INTO pet_owner(owner_id, owner_name, phone, id_card, address, auth_status) VALUES(1000000003, '赵宇', '13700137003', '440101198808089012', '广州市天河区珠江新城5号', 'N');
INSERT INTO pet_owner(owner_id, owner_name, phone, id_card, address, auth_status) VALUES(1000000004, '苏晴', '13600136004', '510101199203033456', '深圳市南山区科技园20号', 'Y');
INSERT INTO pet_owner(owner_id, owner_name, phone, id_card, address, auth_status) VALUES(1000000005, '李浩', '13500135005', '210101199307077890', '成都市武侯区锦江南路15号', 'Y');

-- 插入宠物数据
INSERT INTO pet(pet_id, owner_id, pet_name, breed, gender, age, weight, health_status, diet_taboo, vaccine_due) VALUES(80000001, 1000000001, '煤球', '英短蓝猫', '公', 2, 4.5, '健康', '忌牛奶、巧克力', '2024-06-15');
INSERT INTO pet(pet_id, owner_id, pet_name, breed, gender, age, weight, health_status, diet_taboo, vaccine_due) VALUES(80000002, 1000000002, '布丁', '金毛寻回犬', '母', 3, 25.3, '健康', '忌洋葱、葡萄', '2024-08-20');
INSERT INTO pet(pet_id, owner_id, pet_name, breed, gender, age, weight, health_status, diet_taboo, vaccine_due) VALUES(80000003, 1000000004, '糯米', '布偶猫', '绝育', 1, 3.2, '健康', '忌生肉、海鲜', '2024-05-10');
INSERT INTO pet(pet_id, owner_id, pet_name, breed, gender, age, weight, health_status, diet_taboo, vaccine_due) VALUES(80000004, 1000000005, '可乐', '柯基犬', '公', 2, 12.8, '轻微皮肤病', '忌辛辣、油腻', '2024-07-05');
INSERT INTO pet(pet_id, owner_id, pet_name, breed, gender, age, weight, health_status, diet_taboo, vaccine_due) VALUES(80000005, 1000000001, '雪球', '银渐层', '母', 1, 3.8, '健康', '忌甜食、咸食', '2024-09-12');

-- 插入寄养点数据
INSERT INTO foster_home(foster_id, foster_name, address, contact_person, contact_phone, service_type, capacity, price_standard, star_rating, audit_status) VALUES(5001, '宠乐窝寄养中心', '北京市朝阳区青年路29号', '张姐', '13811112222', '全日托、美容', 20, 150, 4.8, 'Y');
INSERT INTO foster_home(foster_id, foster_name, address, contact_person, contact_phone, service_type, capacity, price_standard, star_rating, audit_status) VALUES(5002, '毛孩子之家', '上海市浦东新区浦三路55号', '李哥', '13922223333', '全日托、上门喂养', 15, 180, 4.6, 'Y');
INSERT INTO foster_home(foster_id, foster_name, address, contact_person, contact_phone, service_type, capacity, price_standard, star_rating, audit_status) VALUES(5003, '爱宠驿站', '广州市天河区天河路30号', '王姨', '13733334444', '半日托、医疗陪护', 10, 120, 4.5, 'P');
INSERT INTO foster_home(foster_id, foster_name, address, contact_person, contact_phone, service_type, capacity, price_standard, star_rating, audit_status) VALUES(5004, '萌宠乐园', '深圳市南山区蛇口路18号', '刘哥', '13644445555', '全日托、训练、美容', 25, 200, 4.9, 'Y');
INSERT INTO foster_home(foster_id, foster_name, address, contact_person, contact_phone, service_type, capacity, price_standard, star_rating, audit_status) VALUES(5005, '宠安寄养点', '成都市武侯区玉林路68号', '陈姐', '13555556666', '全日托、上门喂养', 12, 160, 4.7, 'Y');

-- 插入寄养订单数据
INSERT INTO foster_order(order_id, owner_id, pet_id, foster_id, service_type, start_date, end_date, order_status, pay_amount, pay_time, extra_service) VALUES(202400000001, 1000000001, 80000001, 5001, '全日托', '2024-04-01', '2024-04-07', '已完成', 1050, '2024-03-28', '美容');
INSERT INTO foster_order(order_id, owner_id, pet_id, foster_id, service_type, start_date, end_date, order_status, pay_amount, pay_time, extra_service) VALUES(202400000002, 1000000002, 80000002, 5002, '上门喂养', '2024-04-05', '2024-04-10', '服务中', 1350, '2024-04-01', '无');
INSERT INTO foster_order(order_id, owner_id, pet_id, foster_id, service_type, start_date, end_date, order_status, pay_amount, pay_time, extra_service) VALUES(202400000003, 1000000004, 80000003, 5004, '全日托', '2024-04-08', '2024-04-15', '已接单', 1600, '2024-04-03', '训练');
INSERT INTO foster_order(order_id, owner_id, pet_id, foster_id, service_type, start_date, end_date, order_status, pay_amount, pay_time, extra_service) VALUES(202400000004, 1000000005, 80000004, 5005, '全日托', '2024-04-10', '2024-04-17', '预约中', 1120, NULL, '医疗陪护');
INSERT INTO foster_order(order_id, owner_id, pet_id, foster_id, service_type, start_date, end_date, order_status, pay_amount, pay_time, extra_service) VALUES(202400000005, 1000000001, 80000005, 5001, '半日托', '2024-04-12', '2024-04-19', '预约中', 840, NULL, '无');

-- 插入服务日志数据
INSERT INTO service_log(log_id, order_id, record_time, service_content, attachment_url, recorder) VALUES(9000000001, 202400000001, '2024-04-02 10:00:00', '早餐：猫粮100g，饮水充足；上午：互动玩耍30分钟', '/upload/20240402/1.jpg', '张姐');
INSERT INTO service_log(log_id, order_id, record_time, service_content, attachment_url, recorder) VALUES(9000000002, 202400000002, '2024-04-06 09:30:00', '上门喂养：狗粮200g，遛弯20分钟，精神状态良好', '/upload/20240406/2.jpg', '李哥');
INSERT INTO service_log(log_id, order_id, record_time, service_content, attachment_url, recorder) VALUES(9000000003, 202400000003, '2024-04-09 11:00:00', '早餐：猫粮80g，补充维生素；训练：握手指令练习', '/upload/20240409/3.jpg', '刘哥');
INSERT INTO service_log(log_id, order_id, record_time, service_content, attachment_url, recorder) VALUES(9000000004, 202400000001, '2024-04-03 16:00:00', '晚餐：猫粮100g，小鱼干2条；健康检查：无异常', '/upload/20240403/4.jpg', '张姐');
INSERT INTO service_log(log_id, order_id, record_time, service_content, attachment_url, recorder) VALUES(9000000005, 202400000004, '2024-04-11 08:30:00', '早餐：狗粮150g，皮肤病药膏涂抹；精神状态正常', '/upload/20240411/5.jpg', '陈姐');

-- 插入合作兽医数据
INSERT INTO veterinarian(vet_id, vet_name, hospital, specialty, phone, auth_status) VALUES(6001, '王医生', '北京宠康动物医院', '猫科、皮肤科', '13866667777', 'Y');
INSERT INTO veterinarian(vet_id, vet_name, hospital, specialty, phone, auth_status) VALUES(6002, '李医生', '上海爱宠动物诊所', '犬科、内科', '13977778888', 'Y');
INSERT INTO veterinarian(vet_id, vet_name, hospital, specialty, phone, auth_status) VALUES(6003, '张医生', '广州萌宠动物医院', '外科、疫苗接种', '13788889999', 'N');
INSERT INTO veterinarian(vet_id, vet_name, hospital, specialty, phone, auth_status) VALUES(6004, '刘医生', '深圳宠安动物诊所', '皮肤科、传染病', '13699990000', 'Y');
INSERT INTO veterinarian(vet_id, vet_name, hospital, specialty, phone, auth_status) VALUES(6005, '陈医生', '成都爱康动物医院', '老年宠物护理、牙科', '13500001111', 'Y');

-- 插入评价数据
INSERT INTO evaluation(eval_id, order_id, score, eval_content) VALUES(7001, 202400000001, 5, '寄养环境干净，服务周到，每天都发宠物照片，非常放心！');
INSERT INTO evaluation(eval_id, order_id, score, eval_content) VALUES(7002, 202400000002, 4, '上门喂养及时，宠物状态良好，就是沟通回复稍慢');
INSERT INTO evaluation(eval_id, order_id, score, eval_content) VALUES(7003, 202400000003, 5, '训练效果明显，宠物回来后更听话了，寄养点工作人员很专业');
INSERT INTO evaluation(eval_id, order_id, score, eval_content) VALUES(7004, 202400000005, 4, '半日托服务灵活，价格合理，就是距离有点远');
INSERT INTO evaluation(eval_id, order_id, score, eval_content) VALUES(7005, 202400000004, 5, '医疗陪护很贴心，皮肤病有所好转，感谢工作人员的照顾');

-- 创建存储过程和函数

-- 计算寄养费用函数
DELIMITER $$
CREATE FUNCTION func_calculate_foster_fee(
    p_foster_id INT,
    p_service_type VARCHAR(50),
    p_start_date DATE,
    p_end_date DATE,
    p_extra_service VARCHAR(200)
) RETURNS DECIMAL(8,2)
READS SQL DATA
DETERMINISTIC
BEGIN
    DECLARE v_base_price DECIMAL(6,2);
    DECLARE v_days INT;
    DECLARE v_extra_fee DECIMAL(6,2) DEFAULT 0;
    DECLARE v_total_fee DECIMAL(8,2);
    
    -- 获取基础收费标准
    SELECT price_standard INTO v_base_price FROM foster_home WHERE foster_id = p_foster_id;
    
    -- 计算寄养天数
    SET v_days = DATEDIFF(p_end_date, p_start_date) + 1;
    
    -- 额外服务溢价（如上门喂养+50%，美容+100元）
    IF p_extra_service LIKE '%上门喂养%' THEN
        SET v_extra_fee = v_base_price * v_days * 0.5;
    END IF;
    
    IF p_extra_service LIKE '%美容%' THEN
        SET v_extra_fee = v_extra_fee + 100;
    END IF;
    
    -- 计算总费用
    SET v_total_fee = (v_base_price * v_days) + v_extra_fee;
    
    RETURN v_total_fee;
END$$
DELIMITER ;

-- 查询宠物疫苗到期提醒
DELIMITER $$
CREATE FUNCTION func_pet_vaccine_alert(p_days INT)
RETURNS TEXT
READS SQL DATA
DETERMINISTIC
BEGIN
    DECLARE result TEXT DEFAULT '';
    DECLARE v_pet_id INT;
    DECLARE v_pet_name VARCHAR(50);
    DECLARE v_owner_id INT;
    DECLARE v_vaccine_due DATE;
    DECLARE done INT DEFAULT FALSE;
    
    -- 声明游标
    DECLARE vaccine_cursor CURSOR FOR
        SELECT pet_id, pet_name, owner_id, vaccine_due
        FROM pet
        WHERE vaccine_due BETWEEN CURDATE() AND DATE_ADD(CURDATE(), INTERVAL p_days DAY);
    
    -- 声明异常处理
    DECLARE CONTINUE HANDLER FOR NOT FOUND SET done = TRUE;
    
    -- 打开游标并处理数据
    OPEN vaccine_cursor;
    
    read_loop: LOOP
        FETCH vaccine_cursor INTO v_pet_id, v_pet_name, v_owner_id, v_vaccine_due;
        IF done THEN
            LEAVE read_loop;
        END IF;
        
        -- 将结果拼接为字符串
        SET result = CONCAT(result, 
                           '宠物ID:', v_pet_id, 
                           ', 名称:', v_pet_name, 
                           ', 主人ID:', v_owner_id, 
                           ', 疫苗到期:', v_vaccine_due, '; ');
    END LOOP;
    
    CLOSE vaccine_cursor;
    
    -- 如果没有找到记录，返回提示信息
    IF result = '' THEN
        SET result = '在指定天数内没有疫苗到期的宠物';
    END IF;
    
    RETURN result;
END$$

DELIMITER ;

-- 更新宠物健康状态并触发预警
DELIMITER $$
CREATE PROCEDURE proc_update_pet_health(
    IN p_pet_id INT,
    IN p_new_health VARCHAR(100),
    IN p_log_id BIGINT,
    OUT p_result VARCHAR(500)
)
BEGIN
    DECLARE v_owner_phone VARCHAR(11);
    DECLARE v_affected_rows INT DEFAULT 0;
    DECLARE v_pet_exists INT DEFAULT 0;
    
    DECLARE EXIT HANDLER FOR SQLEXCEPTION
    BEGIN
        ROLLBACK;
        SET p_result = '健康状态更新失败：系统错误';
    END;
    
    DECLARE EXIT HANDLER FOR NOT FOUND
    BEGIN
        ROLLBACK;
        SET p_result = '未查询到该宠物信息，更新失败';
    END;
    
    START TRANSACTION;
    
    -- 检查宠物是否存在
    SELECT COUNT(*) INTO v_pet_exists FROM pet WHERE pet_id = p_pet_id;
    IF v_pet_exists = 0 THEN
        SET p_result = '未查询到该宠物信息，更新失败';
        ROLLBACK;
    ELSE
        -- 更新宠物健康状态
        UPDATE pet SET health_status = p_new_health WHERE pet_id = p_pet_id;
        
        -- 获取受影响的行数
        SELECT ROW_COUNT() INTO v_affected_rows;
        
        -- 若状态为异常，推送提醒给宠主
        IF p_new_health LIKE '%异常%' THEN
            SELECT po.phone INTO v_owner_phone
            FROM pet_owner po
            JOIN pet p ON po.owner_id = p.owner_id
            WHERE p.pet_id = p_pet_id;
            
            -- 模拟推送（实际可对接短信接口）
            SET p_result = CONCAT('宠物健康状态已更新为【', p_new_health, '】，已向宠主（电话：', v_owner_phone, '）发送预警提醒');
        ELSE
            SET p_result = CONCAT('宠物健康状态已更新为【', p_new_health, '】');
        END IF;
        
        -- 关联服务日志（更新日志关联的健康状态）
        UPDATE service_log 
        SET service_content = CONCAT(service_content, ' | 健康状态：', p_new_health) 
        WHERE log_id = p_log_id;
        
        COMMIT;
    END IF;
END$$
DELIMITER ;

-- 触发器1：订单状态变更触发寄养点容量校验
DELIMITER $$
CREATE TRIGGER trg_order_status_change
BEFORE UPDATE ON foster_order
FOR EACH ROW
BEGIN
    DECLARE v_foster_capacity INT;
    DECLARE v_current_order_count INT;
    DECLARE v_foster_exists INT DEFAULT 0;
    
    -- 仅当订单状态从"预约中"变为"已接单"时校验容量
    IF OLD.order_status = '预约中' AND NEW.order_status = '已接单' THEN
        -- 检查寄养点是否存在
        SELECT COUNT(*) INTO v_foster_exists 
        FROM foster_home 
        WHERE foster_id = NEW.foster_id;
        
        IF v_foster_exists = 0 THEN
            SIGNAL SQLSTATE '45001' 
            SET MESSAGE_TEXT = '寄养点不存在';
        ELSE
            -- 获取寄养点容量
            SELECT capacity INTO v_foster_capacity 
            FROM foster_home 
            WHERE foster_id = NEW.foster_id;
            
            -- 计算当前有效订单数量（排除当前订单）
            SELECT COUNT(*) INTO v_current_order_count 
            FROM foster_order 
            WHERE foster_id = NEW.foster_id 
              AND order_status IN ('已接单','服务中')
              AND order_id != NEW.order_id
              AND (
                (start_date <= NEW.end_date AND end_date >= NEW.start_date)
              );
            
            -- 检查容量是否足够
            IF v_current_order_count >= v_foster_capacity THEN
                SIGNAL SQLSTATE '45002' 
                SET MESSAGE_TEXT = '该寄养点当前周期内容量不足，无法接单';
            END IF;
        END IF;
    END IF;
END$$
DELIMITER ;

-- 触发器 2：宠物疫苗到期自动提醒
-- 创建疫苗提醒日志表
CREATE TABLE IF NOT EXISTS vaccine_alert_log (
    id INT AUTO_INCREMENT PRIMARY KEY,
    pet_id INT NOT NULL,
    owner_id INT NOT NULL,
    owner_phone VARCHAR(11),
    pet_name VARCHAR(50),
    vaccine_due DATE,
    alert_message TEXT,
    created_time DATETIME DEFAULT CURRENT_TIMESTAMP
);

DELIMITER $$
CREATE TRIGGER trg_pet_vaccine_alert
BEFORE INSERT ON pet
FOR EACH ROW
BEGIN
    DECLARE v_owner_phone VARCHAR(11);
    DECLARE v_alert_message TEXT;
    
    -- 若疫苗到期日在7天内，触发提醒
    IF NEW.vaccine_due BETWEEN CURDATE() AND DATE_ADD(CURDATE(), INTERVAL 7 DAY) THEN
        -- 获取宠主电话
        SELECT phone INTO v_owner_phone 
        FROM pet_owner 
        WHERE owner_id = NEW.owner_id;
        
        -- 构建提醒消息
        SET v_alert_message = CONCAT('提醒：宠主', v_owner_phone, '的宠物', NEW.pet_name, '疫苗将于', DATE_FORMAT(NEW.vaccine_due, '%Y-%m-%d'), '到期，请及时接种');
        
        -- 插入提醒日志
        INSERT INTO vaccine_alert_log (
            pet_id, owner_id, owner_phone, pet_name, vaccine_due, alert_message
        ) VALUES (
            NEW.pet_id, NEW.owner_id, v_owner_phone, NEW.pet_name, NEW.vaccine_due, v_alert_message
        );
    END IF;
END$$
DELIMITER ;

-- 示例查询语句

-- 查询所有已通过认证的寄养点信息
SELECT * FROM foster_home WHERE audit_status = 'Y';

-- 查询"宠乐窝寄养中心"的所有服务中订单
SELECT fo.*, p.pet_name, po.owner_name
FROM foster_order fo
JOIN pet p ON fo.pet_id = p.pet_id
JOIN pet_owner po ON p.owner_id = po.owner_id
JOIN foster_home fh ON fo.foster_id = fh.foster_id
WHERE fh.foster_name = '宠乐窝寄养中心' AND fo.order_status = '服务中';

-- 查询疫苗1个月内到期的宠物及宠主信息
SELECT p.pet_name, p.breed, p.vaccine_due, po.owner_name, po.phone
FROM pet p
JOIN pet_owner po ON p.owner_id = po.owner_id
WHERE p.vaccine_due BETWEEN CURDATE() AND DATE_ADD(CURDATE(), INTERVAL 30 DAY);

-- 嵌套查询：查询评分5分的寄养点承接的订单
SELECT fo.order_id, fh.foster_name, p.pet_name, fo.start_date, fo.end_date
FROM foster_order fo
JOIN foster_home fh ON fo.foster_id = fh.foster_id
JOIN pet p ON fo.pet_id = p.pet_id
WHERE fh.foster_id IN (
    SELECT foster_id FROM view_foster_service_stat WHERE avg_score = 5
);

-- 嵌套查询：查询有"皮肤病"的宠物的寄养订单及服务日志
SELECT fo.order_id, sl.record_time, sl.service_content
FROM foster_order fo
JOIN service_log sl ON fo.order_id = sl.order_id
WHERE fo.pet_id IN (
    SELECT pet_id FROM pet WHERE health_status LIKE '%皮肤病%'
) AND fo.order_status = '服务中';

-- 查询2024年4月产生的寄养订单总金额
SELECT SUM(pay_amount) AS total_amount FROM foster_order
WHERE pay_time BETWEEN '2024-04-01' AND '2024-04-30';

-- 数据更新语句示例

-- 更新"毛孩子之家"的基础收费标准为190元/天
SET SQL_SAFE_UPDATES = 0;
UPDATE foster_home SET price_standard = 190 WHERE foster_name = '毛孩子之家';

-- 更新宠主赵宇的认证状态为通过
UPDATE pet_owner SET auth_status = 'Y' WHERE owner_name = '赵宇';

-- 更新订单ID为202400000004的状态为"服务中"，并记录支付时间
UPDATE foster_order
SET order_status = '服务中', pay_time = '2024-04-08 10:00:00'
WHERE order_id = 202400000004;

-- 更新宠物"可乐"的健康状态为"健康"，疫苗到期日延长至2024-10-05
UPDATE pet
SET health_status = '健康', vaccine_due = '2024-10-05'
WHERE pet_name = '可乐';

-- 更新寄养点"爱宠驿站"的审核状态为通过，星级评分为4.6
UPDATE foster_home
SET audit_status = 'Y', star_rating = 4.6
WHERE foster_name = '爱宠驿站';

-- 更新服务日志ID为9000000005的服务内容，补充"皮肤恢复良好"
UPDATE service_log
SET service_content = CONCAT(service_content, ' | 皮肤恢复良好')
WHERE log_id = 9000000005;
SET SQL_SAFE_UPDATES = 1;

SELECT '宠物寄养管理系统数据库脚本执行完成！' AS message;