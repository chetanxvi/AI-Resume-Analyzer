import ast
import importlib.util
from pathlib import Path

ROOT = Path(__file__).parent
spec = importlib.util.spec_from_file_location('role_utils', ROOT / 'utils.py')
utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(utils)

# Validate extraction coverage for each domain using representative job-ad language.
cases = {
    'frontend': 'HTML CSS JavaScript React responsive design accessibility Git',
    'backend': 'Python REST API SQL database design authentication Docker Redis',
    'cyber_soc': 'Networking Linux SIEM incident response log analysis Windows TCP/IP threat intelligence',
    'cyber_pentest': 'Linux penetration testing OWASP Burp Suite Nmap vulnerability assessment Kali Linux',
    'uiux_design': 'Figma user research wireframing prototyping usability testing visual design typography',
    'data_analyst': 'SQL Excel statistics Power BI data visualization Python data cleaning',
    'data_science': 'Python statistics SQL pandas numpy machine learning model evaluation scikit-learn',
    'devops': 'Linux Git CI/CD Docker Kubernetes scripting monitoring Terraform Jenkins',
    'database': 'SQL database design MySQL PostgreSQL backup and recovery performance tuning data modeling',
    'qa': 'software testing test cases manual testing bug tracking regression testing API testing Selenium pytest',
}
for domain, text in cases.items():
    found = set(utils.extract_skills(text))
    assert found, f'No skills extracted for {domain}'

# Extract the role helper functions/constants from app.py without importing Flask/model startup.
tree = ast.parse((ROOT / 'app.py').read_text(encoding='utf-8'))
nodes = [n for n in tree.body if isinstance(n, (ast.Assign, ast.FunctionDef)) and (
    (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'ROLE_DOMAIN_PROFILES' for t in n.targets))
    or (isinstance(n, ast.FunctionDef) and n.name in {'identify_role_domain', 'enrich_role_profile_skills'})
)]
namespace = {'re': __import__('re')}
exec(compile(ast.Module(body=nodes, type_ignores=[]), '<role-helpers>', 'exec'), namespace)
identify = namespace['identify_role_domain']
enrich = namespace['enrich_role_profile_skills']

expected = {
    'UI/UX Designer': 'uiux_design', 'UI UX Developer': 'uiux_dev',
    'Product Designer': 'product_design', 'SOC Analyst': 'cyber_soc',
    'Penetration Tester': 'cyber_pentest', 'Python Developer': 'backend',
    'Frontend Developer': 'frontend', 'Full Stack Developer': 'fullstack',
    'Data Analyst': 'data_analyst', 'Data Scientist': 'data_science',
    'Machine Learning Engineer': 'ai_ml', 'DevOps Engineer': 'devops',
    'Cloud Engineer': 'cloud', 'Database Administrator': 'database',
    'QA Engineer': 'qa',
}
for title, domain in expected.items():
    assert identify(title) == domain, (title, identify(title), domain)

for title in expected:
    required, preferred = enrich(title, ['Generic Gemini skill'], ['Generic optional skill'])
    assert 1 <= len(required) <= 10, (title, required)
    assert len(preferred) <= 6, (title, preferred)
    assert not ({x.casefold() for x in required} & {x.casefold() for x in preferred}), title

# Role-specific distinctions must be preserved.
soc, _ = enrich('SOC Analyst', [], [])
pentest, _ = enrich('Penetration Tester', [], [])
assert 'SIEM' in soc and 'Incident Response' in soc
assert 'Penetration Testing' in pentest and 'OWASP' in pentest
assert 'SIEM' not in pentest
print('Domain-aware role intelligence tests passed.')
