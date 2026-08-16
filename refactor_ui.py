import sys

with open("app.py", "r", encoding="utf-8") as f:
    lines = f.readlines()

start_idx = -1
for i, line in enumerate(lines):
    if "# Already watched" in line:
        start_idx = i - 1 
        break

end_idx = -1
for i, line in enumerate(lines):
    if "# Footer" in line:
        end_idx = i - 1
        break

if start_idx == -1 or end_idx == -1:
    print("Could not find boundaries")
    sys.exit(1)

sidebar_idx = -1
for i, line in enumerate(lines):
    if 'user_id = st.sidebar.selectbox("👤 Select User ID"' in line:
        sidebar_idx = i
        break

if sidebar_idx != -1:
    lines[sidebar_idx] = 'user_ids = st.sidebar.multiselect("👤 Select User IDs (Max 3)", user_list, default=[user_list[0]], max_selections=3)\nif not user_ids:\n    st.warning("Please select at least one User ID from the sidebar.")\n    st.stop()\n'

to_indent = lines[start_idx:end_idx]

func_def = ["def render_user_dashboard(user_id, model_choice, n_recs):\n"]
indented_body = ["    " + line if line.strip() else "\n" for line in to_indent]

loop_execution = [
    "\nfor uid in user_ids:\n",
    "    render_user_dashboard(uid, model_choice, n_recs)\n",
    "    st.markdown('<br><hr><br>', unsafe_allow_html=True)\n"
]

new_lines = lines[:start_idx] + func_def + indented_body + loop_execution + lines[end_idx:]

with open("app.py", "w", encoding="utf-8") as f:
    f.writelines(new_lines)

print("UI refactored successfully.")
