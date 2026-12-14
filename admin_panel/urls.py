from django.urls import path
from . import views

app_name = 'admin_panel'

urlpatterns = [
    path('login/', views.admin_login, name='login'),
    path('', views.dashboard, name='dashboard'),
    path('users/', views.users_list, name='users'),
    path('users/<int:user_id>/toggle-active/', views.user_toggle_active, name='user_toggle_active'),
    path('scans/', views.scans_list, name='scans'),
    path('scans/<int:scan_id>/delete/', views.admin_scan_delete, name='scan_delete'),
    path('models/', views.model_evaluation, name='model_evaluation'),
    path('models/confusion-matrix.png', views.confusion_matrix_image, name='confusion_matrix'),
    path('iot/', views.iot_overview, name='iot_overview'),
]
