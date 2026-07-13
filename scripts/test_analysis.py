import sys
sys.path.insert(0, "backend")
from app.services.legal_analysis import legal_analysis_service

print("=== 判决预测测试 ===")
result = legal_analysis_service.predict_case("张三昨天晚上在网吧偷了别人一部价值5000元的手机")
print("罪名:", [a["name"] for a in result["accusations"]])
print("要素:", result["elements"])
print("刑期:", result["term_of_imprisonment"]["text"])
print()

print("=== 合同审查测试 ===")
contract = """
房屋租赁合同
1. 承租人逾期支付租金的，每日按应付租金的5%支付违约金。
2. 本合同争议由北京市朝阳区人民法院管辖。
3. 本合同到期后自动续期一年。
4. 出租人享有本合同的最终解释权。
5. 承租人需支付押金5000元，退租时押金不退。
"""
result = legal_analysis_service.review_contract(contract)
print("风险总数:", result["summary"]["total"])
print("高风险:", result["summary"]["high"])
for r in result["risks"][:3]:
    print(f"  [{r['severity']}] {r['risk']}")
print()

print("=== 法言法语翻译测试 ===")
result = legal_analysis_service.translate_to_legal("老板跑路了不发工资")
print("输入:", result["original"])
print("输出:", result["legal"])
print()

result = legal_analysis_service.translate_to_legal("被打了")
print("输入:", result["original"])
print("输出:", result["legal"])
